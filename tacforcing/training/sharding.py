# Based on code from Physical Intelligence’s openpi project, licensed under Apache-2.0.
# Adapted from https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/training/sharding.py
# Modified for TacForcing to shard model and optimizer state during training.

import contextlib

import jax
import numpy as np

BATCH_AXIS = "batch"
FSDP_AXIS = "fsdp"

DATA_AXIS = (BATCH_AXIS, FSDP_AXIS)


class _MeshState:
    active_mesh: jax.sharding.Mesh | None = None


def make_mesh(num_fsdp_devices: int) -> jax.sharding.Mesh:
    if jax.device_count() % num_fsdp_devices != 0:
        raise ValueError(
            f"Number of devices {jax.device_count()} must be divisible by the number of FSDP devices {num_fsdp_devices}."
        )
    mesh_shape = (jax.device_count() // num_fsdp_devices, num_fsdp_devices)
    return jax.make_mesh(mesh_shape, (BATCH_AXIS, FSDP_AXIS))


@contextlib.contextmanager
def set_mesh(mesh: jax.sharding.Mesh):
    if _MeshState.active_mesh is not None:
        raise ValueError("Cannot nest set_mesh context managers.")
    _MeshState.active_mesh = mesh
    try:
        yield
    finally:
        _MeshState.active_mesh = None


def activation_sharding_constraint(pytree):
    if _MeshState.active_mesh is None:
        return pytree
    return jax.lax.with_sharding_constraint(
        pytree, jax.sharding.NamedSharding(_MeshState.active_mesh, jax.sharding.PartitionSpec(DATA_AXIS))
    )


def fsdp_sharding(pytree, mesh):
    def partition(array):
        spec = [None] * len(array.shape)
        size = np.prod(array.shape) * np.dtype(array.dtype).itemsize
        if mesh.shape[FSDP_AXIS] > 1 and len(spec) >= 2 and size >= 4 * 2**20:
            for axis in np.argsort(array.shape)[::-1]:
                if array.shape[axis] % mesh.shape[FSDP_AXIS] == 0:
                    spec[axis] = FSDP_AXIS
                    break
        return jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(*spec))

    return jax.tree.map(partition, pytree)
