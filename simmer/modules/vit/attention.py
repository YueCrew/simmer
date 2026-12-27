from collections.abc import Callable

import jax
import jax.numpy as jnp
import jaxtyping as jt
from flax import linen as nn

# type alias for RoPE callback: (q, k) -> (q_rotated, k_rotated)
RopeFn = Callable[[jax.Array, jax.Array], tuple[jax.Array, jax.Array]]


class RMSNorm(nn.Module):
    """Apply Root Mean Square Layer Normalization over the last axis (no bias).

    Attributes:
        eps: Epsilon value for numerical stability.
    """

    eps: float = 1e-6

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        """Normalize ``x`` by its root mean square along the last axis, computed in float32."""
        scale = self.param("scale", nn.initializers.ones, (x.shape[-1],))
        orig_dtype = x.dtype
        x = x.astype(jnp.float32)
        rms = jnp.sqrt(jnp.mean(x**2, axis=-1, keepdims=True) + self.eps)
        return (x / rms * scale.astype(jnp.float32)).astype(orig_dtype)


class Attention(nn.Module):
    """Multi-head self-attention: project -> QK-norm -> RoPE -> attend -> project.

    Attributes:
        dim: Model embedding dimension.
        num_heads: Number of attention heads.
        qk_norm: Whether to apply RMSNorm to queries and keys.
    """

    dim: int
    num_heads: int
    qk_norm: bool = True

    @nn.compact
    def __call__(
        self,
        x: jt.Float[jax.Array, "B N D"],
        rope_fn: RopeFn | None = None,
        mask: jt.Bool[jax.Array, "B 1 1 N"] | None = None,
    ) -> jt.Float[jax.Array, "B N D"]:
        """Apply multi-head self-attention.

        Args:
            x: Input sequence.
            rope_fn: Optional callback applying rotary embeddings to ``(q, k)``.
            mask: Optional mask, True for tokens to attend to.

        Returns:
            out: Attention output.
        """
        B, N, _ = x.shape
        head_dim = self.dim // self.num_heads

        qkv = nn.Dense(
            features=3 * self.dim,
            use_bias=False,
            kernel_init=nn.initializers.xavier_uniform(),
            name="qkv_proj",
        )(x)
        q, k, v = (y.reshape(B, N, self.num_heads, head_dim) for y in jnp.split(qkv, 3, axis=-1))

        if self.qk_norm:
            q = RMSNorm(name="q_norm")(q)
            k = RMSNorm(name="k_norm")(k)

        if rope_fn is not None:
            q, k = rope_fn(q, k)

        out = jax.nn.dot_product_attention(q * (head_dim**-0.5), k, v, mask=mask, scale=1.0)

        return nn.Dense(
            features=self.dim,
            use_bias=False,
            kernel_init=nn.initializers.xavier_uniform(),
            name="out_proj",
        )(out.reshape(B, N, self.dim))
