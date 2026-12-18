import augmax
import jax
import jax.numpy as jnp
from flax import nnx
from flax.nnx import bridge

from tacforcing.config import ACTION_DIM, BLOCK_SIZE, DENOISE_STEPS, HORIZON, NUM_BLOCKS
from tacforcing.models import gemma
from tacforcing.models.ftp_encoder import FTPTactileEncoder
from tacforcing.models.siglip import SigLIP


def augment(images, rng):
    crop = [augmax.RandomCrop(212, 212), augmax.Resize(224, 224), augmax.Rotate((-5, 5))]
    jitter = augmax.ColorJitter(brightness=0.3, contrast=0.4, saturation=0.5)
    keys = jax.random.split(rng, images.shape[0])
    results = []
    for view, image in enumerate(jnp.moveaxis(images, 1, 0)):
        transform = augmax.Chain(*(crop if view == 0 else []), jitter)
        results.append(jax.vmap(transform)(keys, image / 2 + 0.5) * 2 - 1)
    return jnp.stack(results, axis=1)


def time_embedding(time, width):
    fraction = jnp.linspace(0.0, 1.0, width // 2)
    periods = 4e-3 * 1000.0**fraction
    angle = jnp.einsum("...i,j->...ij", time, 1.0 / periods * 2 * jnp.pi, precision=jax.lax.Precision.HIGHEST)
    return jnp.concatenate([jnp.sin(angle), jnp.cos(angle)], axis=-1)


def streaming_schedule():
    steps = jnp.arange(DENOISE_STEPS + 1)[:, None]
    ends = (jnp.arange(NUM_BLOCKS)[None, :] + 1) * DENOISE_STEPS / NUM_BLOCKS
    times = jnp.clip(1.0 - steps / ends, 0.0, 1.0)
    return jnp.repeat(times, BLOCK_SIZE, axis=1)[:, None, :]


def attention_mask(prefix, block, *, cached):
    batch, length = prefix.shape
    actions = jnp.ones((batch, HORIZON, HORIZON), dtype=bool)
    context = jnp.broadcast_to(prefix[:, None, :], (batch, HORIZON, length))
    if block is None:
        suffix = jnp.concatenate([context, actions], axis=-1)
    else:
        aligned = jnp.arange(HORIZON)[None, :] // BLOCK_SIZE == block[:, None]
        fingers = jnp.broadcast_to(aligned[..., None], (batch, HORIZON, 2))
        action_rows = jnp.concatenate([context, fingers, actions], axis=-1)
        tactile_rows = jnp.pad(jnp.ones((batch, 2, 2), dtype=bool), ((0, 0), (0, 0), (length, HORIZON)))
        suffix = jnp.concatenate([tactile_rows, action_rows], axis=1)
    if cached:
        return suffix
    prefix_rows = prefix[:, :, None] & prefix[:, None, :]
    prefix_rows = jnp.pad(prefix_rows, ((0, 0), (0, 0), (0, suffix.shape[1])))
    return jnp.concatenate([prefix_rows, suffix], axis=1)


class TacForcing(nnx.Module):
    def __init__(self, rngs):
        vision_language = gemma.Config(2048, 18, 16384, 8, 1, 256)
        action = gemma.Config(1024, 18, 4096, 8, 1, 256)
        llm = bridge.ToNNX(gemma.Module(configs=[vision_language, action], embed_dtype="bfloat16"))
        llm.lazy_init(rngs=rngs, method="init", use_adarms=[False, True])
        img = bridge.ToNNX(SigLIP(vision_language.width))
        img.lazy_init(jnp.zeros((1, 224, 224, 3)), rngs=rngs)
        self.PaliGemma = nnx.Dict(llm=llm, img=img)
        self.action_in_proj = nnx.Linear(ACTION_DIM, action.width, rngs=rngs)
        self.time_mlp_in = nnx.Linear(action.width, action.width, rngs=rngs)
        self.time_mlp_out = nnx.Linear(action.width, action.width, rngs=rngs)
        self.action_out_proj = nnx.Linear(action.width, ACTION_DIM, rngs=rngs)
        self.tactile_encoder = FTPTactileEncoder(action.width, rngs=rngs)

    def prefix(self, batch, augment_rng=None):
        images = batch["images"]
        if augment_rng is not None:
            images = augment(images, augment_rng)
        views = [self.PaliGemma.img(images[:, index]) for index in range(3)]
        text = self.PaliGemma.llm(batch["tokens"], method="embed")
        vision_mask = jnp.repeat(batch["views"], views[0].shape[1], axis=1)
        mask = jnp.concatenate([vision_mask, batch["token_mask"]], axis=1)
        return jnp.concatenate([*views, text], axis=1), mask

    def encode_tactile(self, images):
        left = self.tactile_encoder(images[:, 0], 0)
        right = self.tactile_encoder(images[:, 1], 1)
        return jnp.concatenate([left, right], axis=1)

    def velocity(self, x, time, prefix, prefix_mask, tactile=None, block=None, cache=None):
        suffix = self.action_in_proj(x)
        condition = time_embedding(time, self.action_in_proj.out_features)
        condition = nnx.swish(self.time_mlp_out(nnx.swish(self.time_mlp_in(condition))))
        if tactile is not None:
            suffix = jnp.concatenate([tactile, suffix], axis=1)
            condition = jnp.pad(condition, ((0, 0), (2, 0), (0, 0)))
        mask = attention_mask(prefix_mask, block, cached=cache is not None)
        positions = prefix_mask.sum(axis=1, keepdims=True) + jnp.arange(suffix.shape[1])
        if cache is None:
            positions = jnp.concatenate([jnp.cumsum(prefix_mask, axis=1) - 1, positions], axis=1)
        (_, output), _ = self.PaliGemma.llm(
            [prefix, suffix],
            mask=mask,
            positions=positions,
            kv_cache=cache,
            adarms_cond=[None, condition],
        )
        return self.action_out_proj(output[:, -HORIZON:])

    def loss(self, rng, batch, streaming, *, train=True):
        actions = batch["actions"]
        size = actions.shape[0]
        if streaming:
            image_rng, noise_rng, _, _, _, phase_rng, _ = jax.random.split(rng, 7)
            phase = jax.random.uniform(phase_rng, (size, 1))
            current = jnp.floor(phase[:, 0] * NUM_BLOCKS).astype(jnp.int32)
            times = jnp.clip(1.0 - phase * NUM_BLOCKS / (jnp.arange(NUM_BLOCKS) + 1), 0.0, 1.0)
            time = jnp.repeat(times, BLOCK_SIZE, axis=1)
            frames = batch["tactile"][jnp.arange(size), current]
            tactile = self.encode_tactile(frames.astype(jnp.float32) * (1.0 / 255.0))
            fraction = time[..., None]
        else:
            image_rng, noise_rng, time_rng = jax.random.split(rng, 3)
            time = jax.random.beta(time_rng, 1.5, 1, (size,)) * 0.999 + 0.001
            fraction = time[:, None, None]
            current = tactile = None

        prefix, mask = self.prefix(batch, image_rng if train else None)
        noise = jax.random.normal(noise_rng, actions.shape)
        noisy = fraction * noise + (1 - fraction) * actions
        velocity = self.velocity(noisy, time, prefix, mask, tactile, current)
        loss = jnp.square(velocity - (noise - actions)).mean(axis=-1)
        if streaming:
            loss = loss * (time > 5e-4)
        return loss.mean()

    def prepare(self, rng, batch):
        prefix, mask = self.prefix(batch)
        positions = jnp.cumsum(mask, axis=1) - 1
        _, cache = self.PaliGemma.llm(
            [prefix, None], positions=positions, mask=mask[:, :, None] & mask[:, None, :]
        )
        noise = jax.random.normal(rng, (mask.shape[0], HORIZON, ACTION_DIM))
        return noise, mask, cache

    def denoise(self, actions, times, deltas, mask, cache, tactile, block):
        def step(x, inputs):
            time, delta = inputs
            velocity = self.velocity(x, time, None, mask, tactile, block, cache)
            return x + delta[..., None] * velocity, None

        return jax.lax.scan(step, actions, (times, deltas))[0]
