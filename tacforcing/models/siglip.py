# Copyright 2024 Big Vision Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Adapted from https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models/siglip.py
# Modified for TacForcing to provide the vision encoder used by the policy.

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np

import tacforcing.training.sharding as sharding


class MlpBlock(nn.Module):
    mlp_dim: int | None = None
    dtype_mm: str = "float32"

    @nn.compact
    def __call__(self, x):
        inits = {
            "kernel_init": nn.initializers.xavier_uniform(),
            "bias_init": nn.initializers.normal(stddev=1e-6),
        }

        _, _, d = x.shape
        x = nn.Dense(self.mlp_dim or 4 * d, dtype=self.dtype_mm, **inits)(x)
        x = nn.gelu(x)
        return nn.Dense(d, dtype=self.dtype_mm, **inits)(x)


class Encoder1DBlock(nn.Module):
    mlp_dim: int | None = None
    num_heads: int = 12
    dtype_mm: str = "float32"

    @nn.compact
    def __call__(self, x):
        x = sharding.activation_sharding_constraint(x)
        y = nn.LayerNorm(dtype=self.dtype_mm)(x)
        y = nn.MultiHeadDotProductAttention(
            num_heads=self.num_heads,
            kernel_init=nn.initializers.xavier_uniform(),
            deterministic=True,
            dtype=self.dtype_mm,
        )(y, y)
        y = sharding.activation_sharding_constraint(y)
        x = x + y

        y = nn.LayerNorm(dtype=self.dtype_mm)(x)
        y = MlpBlock(
            mlp_dim=self.mlp_dim,
            dtype_mm=self.dtype_mm,
        )(y)
        y = sharding.activation_sharding_constraint(y)
        x = x + y
        x = sharding.activation_sharding_constraint(x)
        return x, None


class Encoder(nn.Module):
    depth: int
    mlp_dim: int | None = None
    num_heads: int = 12
    dtype_mm: str = "float32"

    @nn.compact
    def __call__(self, x):
        block = nn.remat(
            Encoder1DBlock,
            prevent_cse=False,
            policy=jax.checkpoint_policies.nothing_saveable,
        )
        x, _ = nn.scan(
            block,
            variable_axes={"params": 0},
            split_rngs={"params": True},
            in_axes=nn.broadcast,
            length=self.depth,
        )(
            name="encoderblock",
            dtype_mm=self.dtype_mm,
            mlp_dim=self.mlp_dim,
            num_heads=self.num_heads,
        )(x)
        return nn.LayerNorm(name="encoder_norm", dtype=self.dtype_mm)(x)


class SigLIP(nn.Module):
    output_dim: int
    dtype: str = "bfloat16"

    @nn.compact
    def __call__(self, image):
        patches = nn.Conv(
            1152, (14, 14), strides=(14, 14), padding="VALID", name="embedding", dtype=jnp.float32
        )(image.astype(jnp.float32))
        tokens = patches.reshape(patches.shape[0], -1, 1152)
        positions = self.param(
            "pos_embedding",
            nn.initializers.normal(stddev=1 / np.sqrt(1152)),
            (1, tokens.shape[1], 1152),
            jnp.float32,
        )
        encoded = Encoder(depth=27, mlp_dim=4304, num_heads=16, dtype_mm=self.dtype, name="Transformer")(
            (tokens + positions).astype(self.dtype)
        )
        return nn.Dense(self.output_dim, dtype=self.dtype, name="head", kernel_init=nn.initializers.zeros)(
            encoded
        )
