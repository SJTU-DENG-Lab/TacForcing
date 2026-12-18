import json
import math
from dataclasses import asdict

import jax
import jax.numpy as jnp
import optax
from flax import nnx, struct

from tacforcing.data.dataset import Dataset, batches, episodes
from tacforcing.data.normalize import compute_stats, load_checkpoint_stats, load_stats, save_stats
from tacforcing.models.tacforcing import TacForcing
from tacforcing.training import checkpoint, sharding
from tacforcing.training.optimizer import optimizer


@struct.dataclass
class TrainState:
    step: jax.Array
    params: nnx.State
    opt_state: optax.OptState
    ema_params: nnx.State | None


def initialize(rng, tx, weights=None):
    _, model_rng = jax.random.split(rng)
    model = TacForcing(nnx.Rngs(model_rng))
    params = nnx.state(model)
    if weights is not None:
        params.replace_by_pure_dict(weights)
    return TrainState(jnp.array(0), params, tx.init(params), params)


def make_step(graph, tx, rng, decay):
    def step(state, batch, streaming):
        key = jax.random.fold_in(rng, state.step)

        def objective(params):
            model = nnx.merge(graph, params)
            return model.loss(key, batch, streaming)

        loss, grads = jax.value_and_grad(objective)(state.params)
        updates, opt_state = tx.update(grads, state.opt_state, state.params)
        params = optax.apply_updates(state.params, updates)
        ema = jax.tree.map(lambda old, new: decay * old + (1 - decay) * new, state.ema_params, params)
        if not streaming:
            params["tactile_encoder"] = state.params["tactile_encoder"]
            ema["tactile_encoder"] = state.ema_params["tactile_encoder"]
        return TrainState(state.step + 1, params, opt_state, ema), (loss, optax.global_norm(grads))

    return step


def train(config, task, data, base, ftp, tokenizer, output, resume):
    mesh = sharding.make_mesh(config.fsdp_devices)
    if jax.process_count() != 1 or config.batch_size % jax.device_count():
        raise ValueError("Use one host and a batch size divisible by the number of visible devices")
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    data_spec = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    files = list(episodes(data / task, config.max_episodes))
    root = output.resolve()
    saved = root / "checkpoints"
    settings = {"task": task, "data": str(data.resolve()), "config": asdict(config)}
    metadata = root / "run.json"
    latest = None
    if resume:
        if json.loads(metadata.read_text()) != settings:
            raise ValueError("Resume requires the original task, dataset and configuration")
        latest = max(
            (path for path in saved.iterdir() if path.name.isdigit()),
            key=lambda path: int(path.name),
            default=None,
        )
        if latest is None:
            raise FileNotFoundError(f"No complete checkpoints in {saved}")
        stats = load_checkpoint_stats(latest, task, episodes=config.norm_stats_max_episodes)
    else:
        for path in (base / "params", ftp / task / "ftp_tactile_jax.npz", tokenizer):
            if not path.exists():
                raise FileNotFoundError(path)
        root.mkdir(parents=True, exist_ok=False)
        saved.mkdir()
        metadata.write_text(json.dumps(settings, indent=2))
        print(f"Computing statistics from the first {config.norm_stats_max_episodes} episodes", flush=True)
        stats = compute_stats(path for path, _ in files[: config.norm_stats_max_episodes])
        path = root / "assets" / "norm_stats.json"
        save_stats(path, stats)
        stats = load_stats(path)

    train_rng, init_rng = jax.random.split(jax.random.key(config.seed))
    tx = optimizer(config)
    graph = nnx.graphdef(nnx.eval_shape(lambda: TacForcing(nnx.Rngs(0))))

    def init(rng, weights=None):
        return initialize(rng, tx, weights)

    template = jax.eval_shape(init, init_rng)
    spec = sharding.fsdp_sharding(template, mesh)
    if latest is None:
        print("Loading pi0.5 and FTP parameters", flush=True)
        weights = checkpoint.load_weights(
            template.params, base / "params", ftp / task / "ftp_tactile_jax.npz"
        )
        state = jax.jit(init, in_shardings=replicated, out_shardings=spec, donate_argnums=(1,))(
            init_rng, weights
        )
        del weights
    else:
        state = checkpoint.restore(latest, template, spec)
    start = int(state.step)
    if start >= config.steps:
        print(f"Already completed {start} steps")
        return
    print(f"Preparing {len(files)} episodes for {task}", flush=True)
    dataset = Dataset(files, root / "cache", task, tokenizer, stats)
    iterator = batches(dataset, config)
    update = jax.jit(
        make_step(graph, tx, train_rng, config.ema_decay),
        in_shardings=(spec, data_spec),
        out_shardings=(spec, replicated),
        static_argnums=(2,),
    )
    with sharding.set_mesh(mesh):
        for step in range(start, config.steps):
            streaming = step >= config.non_tactile_warmup_steps
            if step in (start, config.non_tactile_warmup_steps):
                print(
                    f"Step {step}: {'streaming with tactile' if streaming else 'shared time without tactile'}",
                    flush=True,
                )
            batch = next(iterator)
            if not streaming:
                del batch["tactile"]
            batch = jax.device_put(batch, data_spec)
            batch["images"] = batch["images"].astype(jnp.float32) / 255.0 * 2.0 - 1.0
            state, metrics = update(state, batch, streaming)
            loss, grad_norm = map(float, metrics)
            if not math.isfinite(loss) or not math.isfinite(grad_norm):
                raise FloatingPointError(f"Non-finite loss or gradient at step {step}")
            if step % config.log_freq == 0 or step in (
                start,
                config.non_tactile_warmup_steps,
                config.steps - 1,
            ):
                print(f"Step {step}: loss={loss:.6f} grad_norm={grad_norm:.4f}", flush=True)
            if (step > 0 and step % config.save_freq == 0) or step == config.steps - 1:
                checkpoint.save(saved, state, stats, config.keep_period)
                print(f"Saved {saved / str(step)}", flush=True)
