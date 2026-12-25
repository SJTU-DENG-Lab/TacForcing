import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from tacforcing.config import BLOCK_SIZE, DENOISE_STEPS, NUM_BLOCKS, WRIST_TASKS
from tacforcing.data.normalize import load_checkpoint_stats
from tacforcing.data.transforms import Inputs
from tacforcing.models.tacforcing import streaming_schedule
from tacforcing.training.checkpoint import inference_model


class Policy:
    def __init__(self, checkpoint, task, tokenizer):
        stats = load_checkpoint_stats(checkpoint, task)
        self.inputs = Inputs(tokenizer, stats)
        self.use_wrist = task in WRIST_TASKS
        self.actions = stats["actions"]
        self.actions.q01 = self.actions.q01.astype(np.float32)
        self.actions.q99 = self.actions.q99.astype(np.float32)
        graph, self.params = inference_model(checkpoint)

        def compile_method(name):
            return jax.jit(lambda params, *args: getattr(nnx.merge(graph, params), name)(*args))

        self.prepare = compile_method("prepare")
        self.encode = compile_method("encode_tactile")
        self.denoise = compile_method("denoise")
        self.rng = jax.random.key(0)
        schedule = streaming_schedule()
        self.times = schedule[:-1]
        self.deltas = schedule[1:] - self.times
        self.index = NUM_BLOCKS

    def start(self, head, wrist, state, instruction, tactile):
        if self.use_wrist and wrist is None:
            raise ValueError("This task requires a wrist image")
        batch = self.inputs(head, wrist if self.use_wrist else None, state, str(instruction))
        batched = jax.tree.map(lambda value: value[None], batch)
        batched["images"] = jnp.asarray(batched["images"], dtype=jnp.float32) / 255.0 * 2.0 - 1.0
        self.rng, rng = jax.random.split(self.rng)
        self.x, self.mask, self.cache = self.prepare(self.params, rng, batched)
        self.index = 0
        return self.advance(tactile)

    def advance(self, tactile):
        if self.index >= NUM_BLOCKS:
            raise RuntimeError("Start a new action chunk before requesting another block")
        if tactile.shape != (2, 224, 224, 3) or tactile.dtype != np.uint8:
            raise ValueError("Expected two 224x224 uint8 tactile frames")
        tokens = self.encode(self.params, tactile[None].astype(np.float32) / 255.0)
        n = DENOISE_STEPS // NUM_BLOCKS
        segment = slice(self.index * n, (self.index + 1) * n)
        self.x = self.denoise(
            self.params,
            self.x,
            self.times[segment],
            self.deltas[segment],
            self.mask,
            self.cache,
            tokens,
            jnp.array([self.index], dtype=jnp.int32),
        )
        start = self.index * BLOCK_SIZE
        values = np.asarray(self.x[0, start : start + BLOCK_SIZE, :8])
        self.index += 1
        return self.actions.unnormalize(values)
