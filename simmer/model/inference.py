from __future__ import annotations

from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import jaxtyping as jt
from flax import struct

from simmer.loading import build_model_and_params
from simmer.modules.types import DenseEmbedding, TextInput
from simmer.preprocessing import build_video_input
from simmer.similarity import mean_max_similarity


@struct.dataclass
class Embedding:
    """Token embeddings of a batch of videos or texts.

    Attributes:
        emb: Token embeddings ``[B, N, D]``.
        mask: ``[B, N]`` mask, True for valid tokens. None if all tokens are valid.
    """

    emb: DenseEmbedding
    mask: jt.Bool[jax.Array, "B N"] | None = None


class SimmerModel:
    """A pair of video and text encoders with their parameters.

    ``embed_video``, ``embed_text`` and ``similarity`` are all most users need. ``apply_video`` and ``apply_text`` are
    the same encoders with explicit parameters, for callers that place parameters and inputs on several devices.
    """

    def __init__(self, video_model: Any, text_model: Any, params: dict[str, Any]) -> None:
        """Wrap instantiated encoders and their ``{"video": ..., "text": ...}`` parameters."""
        self.video_model = video_model
        self.text_model = text_model
        self.params = params

    @partial(jax.jit, static_argnums=0)
    def apply_video(
        self,
        params: dict[str, Any],
        frames: jt.Float[jax.Array, "B T H W 3"],
        positions_t: jt.Float[jax.Array, " T"] | None = None,
    ) -> Embedding:
        """Encode RGB frames in ``[0, 1]``. Runs in the dtype of ``params``. See ``build_video_input``."""
        dtype = jax.tree.leaves(params["video"])[0].dtype
        out = self.video_model.encode(params["video"], build_video_input(frames.astype(dtype), positions_t))
        (emb,) = out.embeddings.values()
        return Embedding(emb=emb)

    @partial(jax.jit, static_argnums=0)
    def apply_text(self, params: dict[str, Any], tokens: TextInput) -> Embedding:
        """Encode the output of ``tokenize``."""
        out = self.text_model.encode(params["text"], tokens)
        (emb,) = out.embeddings.values()
        return Embedding(emb=emb, mask=tokens.paddings)

    def tokenize(self, texts: list[str]) -> TextInput:
        """Tokenize texts, padded or truncated to 64 tokens."""
        return self.text_model.tokenize(texts)

    def embed_video(self, frames: jt.Float[jax.typing.ArrayLike, "B T H W 3"]) -> Embedding:
        """Embed videos given as RGB frames in ``[0, 1]``, see ``simmer.video.load_video``."""
        return self.apply_video(self.params, jnp.asarray(frames))

    def embed_text(self, texts: list[str]) -> Embedding:
        """Embed a list of texts."""
        return self.apply_text(self.params, self.tokenize(texts))

    @partial(jax.jit, static_argnums=0)
    def similarity(self, video: Embedding, text: Embedding) -> jt.Float[jax.Array, "B_video B_text"]:
        """Score every video against every text: the mean over text tokens of the max cosine over video tokens."""
        return mean_max_similarity(text.emb, video.emb, text.mask, video.mask).T


def load_model(name_or_path: str, dtype: Any = jnp.float32) -> SimmerModel:
    """Load a released model.

    Args:
        name_or_path: Model name (e.g., ``"simmer-b-cd"``), downloaded on first use, or path to a checkpoint directory.
        dtype: Dtype of the parameters and of the computation.

    Returns:
        model: The model, ready for inference.
    """
    return SimmerModel(*build_model_and_params(name_or_path, dtype))
