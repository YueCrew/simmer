from __future__ import annotations

import jax
import jaxtyping as jt
import numpy as np
from flax import struct

type DenseEmbedding = jt.Float[jax.Array, "B N D"]


@struct.dataclass
class TextInput:
    """Hold token IDs and padding for text model inputs.

    Attributes:
        token_ids: Token IDs, shape ``[*B, L]``.
        paddings: Validity mask, shape ``[*B, L]`` (True = valid, False = pad).
    """

    token_ids: jt.Int[jax.Array | np.ndarray, "*B L"]
    paddings: jt.Bool[jax.Array | np.ndarray, "*B L"]


@struct.dataclass
class PatchVideoInput:
    """Hold a standard video model input in 6D patch format.

    Attributes:
        video: Pre-extracted patches [B, T, N, ps_h, ps_w, C].
        spatial_coords: Half-pixel-center normalized coordinates [B, N, 2].
        token_mask: True for the tokens to keep. Shape [B, T*N].
        padding_mask: From resize - True = valid spatial content. Shape [B, N] (flat).
        positions_t: Temporal positions of the frames [B, T]. None means evenly spaced from 0 to 1.
        force_dense: Keep the masked tokens in the sequence instead of dropping them.
    """

    video: jt.Float[jax.Array, "*B T N ps_h ps_w C"]
    spatial_coords: jt.Float[jax.Array, "*B N 2"]
    token_mask: jt.Bool[jax.Array, "*B TN"] | None = None
    padding_mask: jt.Bool[jax.Array, "*B N"] | None = None
    positions_t: jt.Float[jax.Array, "*B T"] | None = None
    force_dense: bool = struct.field(pytree_node=False, default=False)


@struct.dataclass
class EncoderOutput:
    """Hold the output of a base text or video encoder.

    Attributes:
        features: Dense per-token embeddings [B, N, D].
        token_mask: Mask [B, N] of the features, set if the encoder dropped tokens so that the mask of its input no
            longer applies. None means "use the input mask".
    """

    features: DenseEmbedding
    token_mask: jt.Bool[jax.Array, "*B N"] | None = None


@struct.dataclass
class AdaptedEncoderOutput:
    """Hold the output of an adapted encoder (base encoder + named adapters).

    Provides both the embeddings of every adapter and the features before adaptation, in a single forward pass.

    Attributes:
        embeddings: Embeddings [B, N, D] of every adapter, by name.
        features: Dense per-token features [B, N, D] before adapters.
        token_mask: Optional override mask [B, N] aligned with features. See EncoderOutput.token_mask for semantics.
            Forwarded from the base encoder's EncoderOutput.
    """

    embeddings: dict[str, DenseEmbedding]
    features: jt.Float[jax.Array, "B N D_feat"]  # raw pre-adapter dim differs from the adapted embeddings' D
    token_mask: jt.Bool[jax.Array, "*B N"] | None = None
