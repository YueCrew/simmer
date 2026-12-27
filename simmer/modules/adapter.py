from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import jax
import jax.numpy as jnp
import jaxtyping as jt
from flax import linen as nn

from simmer.modules.types import DenseEmbedding
from simmer.modules.vit.attention import Attention, RMSNorm
from simmer.modules.vit.mlp import SiGLUMLP
from simmer.modules.vit.packing import make_attention_mask


class TransformerBlock(nn.Module):
    """Pre-norm transformer block.

    Attributes:
        dim: Token feature dimension.
        num_heads: Number of attention heads.
        mlp_hidden_dim: Hidden dimension of the SiGLU MLP.
        qk_norm: Whether to apply query/key normalization in attention.
    """

    dim: int
    num_heads: int
    mlp_hidden_dim: int
    qk_norm: bool = True

    @nn.compact
    def __call__(
        self, x: jt.Float[jax.Array, "B N D"], mask: jt.Bool[jax.Array, "B 1 1 N"] | None = None
    ) -> jt.Float[jax.Array, "B N D"]:
        """Apply self-attention, then the MLP."""
        h = RMSNorm(name="attn_norm")(x)
        x = x + Attention(dim=self.dim, num_heads=self.num_heads, qk_norm=self.qk_norm, name="attn")(h, mask=mask)
        h = RMSNorm(name="mlp_norm")(x)
        return x + SiGLUMLP(dim=self.dim, hidden_dim=self.mlp_hidden_dim, name="mlp")(h)


class BaseAdapter(nn.Module, ABC):
    """Map encoder features to the shared embedding space.

    Attributes:
        input_dim: Feature dimension of the encoder.
        output_dim: Dimension of the embedding space.
    """

    input_dim: int
    output_dim: int

    @abstractmethod
    def __call__(
        self, x: DenseEmbedding, token_mask: jt.Bool[jax.Array, "B N"] | None = None
    ) -> jt.Float[jax.Array, "B N D_out"]:
        """Transform the features.

        Args:
            x: Encoder features.
            token_mask: Optional mask, True = valid token.

        Returns:
            out: One embedding per token.
        """
        raise NotImplementedError


class MLPAdapter(BaseAdapter):
    """Two-layer GELU MLP, applied to every token.

    Attributes:
        hidden_dim: Hidden layer width, ``max(input_dim, output_dim)`` if None.
    """

    hidden_dim: int | None = None

    @nn.compact
    def __call__(
        self, x: DenseEmbedding, token_mask: jt.Bool[jax.Array, "B N"] | None = None
    ) -> jt.Float[jax.Array, "B N D_out"]:
        """Apply the MLP. The mask is not used."""
        del token_mask
        hidden_dim = self.hidden_dim or max(self.input_dim, self.output_dim)
        h = nn.gelu(nn.Dense(hidden_dim, kernel_init=nn.initializers.xavier_uniform(), name="fc1")(x))
        return nn.Dense(self.output_dim, kernel_init=nn.initializers.xavier_uniform(), name="fc2")(h)


class TransformerDenseAdapter(BaseAdapter):
    """Small transformer that keeps the token dimension.

    Attributes:
        dim: Token dimension of the transformer.
        num_heads: Number of attention heads.
        num_layers: Number of transformer blocks.
        mlp_hidden_dim: Hidden dimension of the MLPs, ``4 * dim`` if None.
        qk_norm: Whether to apply query/key normalization in attention.
    """

    dim: int = 768
    num_heads: int = 12
    num_layers: int = 2
    mlp_hidden_dim: int | None = None
    qk_norm: bool = True

    @nn.compact
    def __call__(
        self, x: DenseEmbedding, token_mask: jt.Bool[jax.Array, "B N"] | None = None
    ) -> jt.Float[jax.Array, "B N D_out"]:
        """Apply the transformer. Tokens attend only to valid tokens."""
        init = nn.initializers.xavier_uniform()
        if self.input_dim != self.dim:
            x = nn.Dense(self.dim, use_bias=False, kernel_init=init, name="in_proj")(x)
        mask = make_attention_mask(token_mask) if token_mask is not None else None
        for i in range(self.num_layers):
            x = TransformerBlock(
                dim=self.dim,
                num_heads=self.num_heads,
                mlp_hidden_dim=self.mlp_hidden_dim or 4 * self.dim,
                qk_norm=self.qk_norm,
                name=f"block_{i}",
            )(x, mask)
        return nn.Dense(self.output_dim, kernel_init=init, name="out_proj")(x)


def init_named_adapters(adapters: dict[str, BaseAdapter]) -> dict[str, Any]:
    """Initialize the parameters of every adapter, returned as ``{name: params}``."""
    rng = jax.random.PRNGKey(0)
    params = {}
    for name, adapter in adapters.items():
        rng, init_rng = jax.random.split(rng)
        params[name] = adapter.init(init_rng, jnp.zeros((1, 8, adapter.input_dim)))["params"]
    return params
