import shutil
import tempfile
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
from flax import nnx, traverse_util

from tacforcing.data.normalize import save_stats
from tacforcing.models.tacforcing import TacForcing


def read_params(path, *, inference):
    path = path.resolve()
    if inference:
        mesh = jax.sharding.Mesh(jax.devices(), ("device",))
        args = ocp.ArrayRestoreArgs(
            sharding=jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec()),
            restore_type=jax.Array,
            dtype=jnp.bfloat16,
        )
    else:
        args = ocp.ArrayRestoreArgs(restore_type=np.ndarray)
    with ocp.PyTreeCheckpointer() as reader:
        item = {"params": reader.metadata(path)["params"]}
        data = reader.restore(
            path,
            ocp.args.PyTreeRestore(
                item=item,
                restore_args=jax.tree.map(lambda _: args, item),
            ),
        )["params"]
    flat = traverse_util.flatten_dict(data)
    if all(key[-1] == "value" for key in flat):
        flat = {key[:-1]: value for key, value in flat.items()}
    return flat


def load_weights(template, path, ftp=None):
    values = read_params(path, inference=ftp is None)
    expected = traverse_util.flatten_dict(template.to_pure_dict())
    if ftp is not None:
        with np.load(ftp) as encoder:
            for key in expected:
                if key[0] != "tactile_encoder":
                    continue
                if key[1] == "output_proj":
                    continue
                values[key] = encoder["_".join(key[1:])]
        expected = {k: v for k, v in expected.items() if k[:2] != ("tactile_encoder", "output_proj")}
    if values.keys() != expected.keys():
        raise ValueError(f"Checkpoint key mismatch: {values.keys() ^ expected.keys()}")
    for key, value in values.items():
        if value.shape != expected[key].shape:
            raise ValueError(f"Shape mismatch for {key}: {value.shape} vs {expected[key].shape}")
    return traverse_util.unflatten_dict(values)


def inference_model(checkpoint):
    model = nnx.eval_shape(lambda: TacForcing(nnx.Rngs(0)))
    graph, params = nnx.split(model)
    params.replace_by_pure_dict(load_weights(params, checkpoint / "params"))
    return graph, params


def save(root, state, stats, keep_period):
    step = int(state.step) - 1
    target = root / str(step)
    if target.exists():
        raise FileExistsError(target)
    with tempfile.TemporaryDirectory(dir=root) as temp, ocp.PyTreeCheckpointer() as writer:
        directory = Path(temp) / str(step)
        save_stats(directory / "assets" / "norm_stats.json", stats)
        writer.save(directory / "params", {"params": state.ema_params})
        writer.save(directory / "train_state", state.replace(ema_params=None))
        directory.rename(target)
    for path in root.iterdir():
        if path.name.isdigit() and int(path.name) < step and int(path.name) % keep_period:
            if (path / "train_state").is_dir() and (path / "params").is_dir():
                shutil.rmtree(path)


def restore(directory, template, shardings):
    def read(reader, name, item, spec):
        args = jax.tree.map(lambda s: ocp.ArrayRestoreArgs(sharding=s), spec)
        return reader.restore(directory / name, ocp.args.PyTreeRestore(item=item, restore_args=args))

    with ocp.PyTreeCheckpointer() as reader:
        state = read(
            reader, "train_state", template.replace(ema_params=None), shardings.replace(ema_params=None)
        )
        ema = read(reader, "params", {"params": template.ema_params}, {"params": shardings.ema_params})
    return state.replace(ema_params=ema["params"])
