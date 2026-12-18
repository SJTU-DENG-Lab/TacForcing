import flax.nnx as nnx
import jax
import jax.numpy as jnp

_FTP_EMBED_DIM = 768
_FTP_HEADS = 12
_FTP_T3_DEPTH = 3
_FTP_TRUNK_DEPTH = 9
_FTP_MLP_RATIO = 4
_FTP_PATCH_SIZE = 16
_FTP_IMAGE_SIZE = 224
_FTP_NUM_PATCHES = (_FTP_IMAGE_SIZE // _FTP_PATCH_SIZE) ** 2
_FTP_SEQ_LEN = _FTP_NUM_PATCHES + 1
_FTP_INTERMEDIATE = 512
_FTP_LN_EPS = 1e-6


class _FTPAttn(nnx.Module):
    def __init__(self, dim: int, num_heads: int, *, rngs: nnx.Rngs):
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.qkv = nnx.Linear(dim, dim * 3, use_bias=True, rngs=rngs)
        self.proj = nnx.Linear(dim, dim, use_bias=True, rngs=rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        batch, length, channels = x.shape
        heads, width = self.num_heads, self.head_dim
        qkv = self.qkv(x).reshape(batch, length, 3, heads, width)
        qkv = jnp.transpose(qkv, (2, 0, 3, 1, 4))
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ jnp.swapaxes(k, -2, -1)) * self.scale
        attn = jax.nn.softmax(attn, axis=-1)
        x = jnp.transpose(attn @ v, (0, 2, 1, 3)).reshape(batch, length, channels)
        return self.proj(x)


class _FTPMlp(nnx.Module):
    def __init__(self, dim: int, mlp_hidden: int, *, rngs: nnx.Rngs):
        self.fc1 = nnx.Linear(dim, mlp_hidden, use_bias=True, rngs=rngs)
        self.fc2 = nnx.Linear(mlp_hidden, dim, use_bias=True, rngs=rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.fc2(jax.nn.gelu(self.fc1(x), approximate=False))


class _FTPBlock(nnx.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: int = 4, *, rngs: nnx.Rngs):
        self.norm1 = nnx.LayerNorm(dim, epsilon=_FTP_LN_EPS, rngs=rngs)
        self.attn = _FTPAttn(dim, num_heads, rngs=rngs)
        self.norm2 = nnx.LayerNorm(dim, epsilon=_FTP_LN_EPS, rngs=rngs)
        self.mlp = _FTPMlp(dim, dim * mlp_ratio, rngs=rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class FTPTactileEncoder(nnx.Module):
    def __init__(self, output_dim: int, *, rngs: nnx.Rngs):
        width = _FTP_EMBED_DIM
        heads = _FTP_HEADS
        ratio = _FTP_MLP_RATIO
        hidden = _FTP_INTERMEDIATE

        self.patch_embed = nnx.Conv(
            3,
            width,
            kernel_size=(_FTP_PATCH_SIZE, _FTP_PATCH_SIZE),
            strides=(_FTP_PATCH_SIZE, _FTP_PATCH_SIZE),
            padding="VALID",
            use_bias=True,
            rngs=rngs,
        )
        self.cls_token = nnx.Param(jnp.zeros((1, 1, width)))
        self.pos_embed = nnx.Param(jnp.zeros((1, _FTP_SEQ_LEN, width)))

        for i in range(_FTP_T3_DEPTH):
            setattr(self, f"t3_block_{i}", _FTPBlock(width, heads, ratio, rngs=rngs))

        for i in range(_FTP_TRUNK_DEPTH):
            setattr(self, f"trunk_block_{i}", _FTPBlock(width, heads, ratio, rngs=rngs))
        self.trunk_norm = nnx.LayerNorm(width, epsilon=_FTP_LN_EPS, rngs=rngs)

        self.image_proj = nnx.Linear(width, hidden, use_bias=True, rngs=rngs)

        self.func_area_emb = nnx.Param(jnp.zeros((2, hidden)))

        self.unified_ln = nnx.LayerNorm(hidden, epsilon=_FTP_LN_EPS, rngs=rngs)
        self.unified_fc1 = nnx.Linear(hidden, hidden, use_bias=True, rngs=rngs)
        self.unified_fc2 = nnx.Linear(hidden, hidden, use_bias=True, rngs=rngs)

        self.output_proj = nnx.Linear(hidden, output_dim, rngs=rngs)

    def __call__(
        self,
        x: jax.Array,
        finger_idx: int = 0,
    ) -> jax.Array:
        batch = x.shape[0]

        x = self.patch_embed(x)
        x = x.reshape(batch, _FTP_NUM_PATCHES, _FTP_EMBED_DIM)

        cls = jnp.broadcast_to(self.cls_token.value, (batch, 1, _FTP_EMBED_DIM))
        x = jnp.concatenate([cls, x], axis=1)
        x = x + self.pos_embed.value

        for i in range(_FTP_T3_DEPTH):
            x = getattr(self, f"t3_block_{i}")(x)

        for i in range(_FTP_TRUNK_DEPTH):
            x = getattr(self, f"trunk_block_{i}")(x)
        x = self.trunk_norm(x)

        cls_feat = x[:, 0, :]

        feat = self.image_proj(cls_feat)

        feat = feat + self.func_area_emb.value[finger_idx]

        feat = self.unified_fc2(jax.nn.gelu(self.unified_fc1(self.unified_ln(feat)), approximate=False))

        feat = self.output_proj(feat)

        return feat[:, None, :]
