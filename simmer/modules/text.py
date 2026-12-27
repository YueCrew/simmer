from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import jax
import jaxtyping as jt
import numpy as np
from gemma import gm

from simmer.modules.adapter import BaseAdapter, init_named_adapters
from simmer.modules.gemma_utils import extract_hidden_states_from_layers, gemma_tokenize, init_gemma
from simmer.modules.types import AdaptedEncoderOutput, EncoderOutput, TextInput


class Gemma3TextModel:
    """Text encoder: hidden states of Gemma 3.

    With query expansion, all padding tokens are replaced by one learned token and take part in the similarity.
    """

    def __init__(
        self,
        gemma_model_class: str = "Gemma3_270M",
        gemma_text_only: bool = True,
        max_length: int = 64,
        add_bos: bool = True,
        hidden_layer_indices: Sequence[int] = (-2,),
        hidden_layer_combine: Literal["single", "average", "concatenate"] = "single",
        query_expansion: bool = False,
        load_checkpoint: bool = True,
    ) -> None:
        """Build Gemma, its tokenizer and the query-expansion token.

        Args:
            gemma_model_class: Name of the Gemma model.
            gemma_text_only: Whether to leave out the vision encoder.
            max_length: Default number of tokens per text.
            add_bos: Whether to prepend the beginning-of-sequence token.
            hidden_layer_indices: Layers whose hidden states are used.
            hidden_layer_combine: How to combine several layers, see ``extract_hidden_states_from_layers``.
            query_expansion: Whether to use query expansion.
            load_checkpoint: Whether to load the pretrained Gemma weights.
        """
        self._max_length = max_length
        self._add_bos = add_bos
        self._layer_indices = tuple(hidden_layer_indices)
        self._layer_combine: Literal["single", "average", "concatenate"] = hidden_layer_combine
        self._query_expansion = query_expansion

        self._tokenizer = gm.text.Gemma3Tokenizer()
        self._expansion_id = int(self._tokenizer.special_tokens.CUSTOM)
        self._model, gemma_params = init_gemma(gemma_model_class, gemma_text_only, max_length, load_checkpoint)
        self._params: dict[str, Any] = {"encoder": gemma_params}
        if query_expansion:
            dim = self._model.config.embed_dim
            self._params["query_expansion_token"] = jax.random.normal(jax.random.PRNGKey(3), (dim,)) * 0.02

    @property
    def params(self) -> dict[str, Any]:
        """The parameter tree ``{"encoder": ..., "query_expansion_token": ...}``."""
        return dict(self._params)

    def tokenize(self, texts: list[str], max_length: int | None = None) -> TextInput:
        """Tokenize texts, padded or truncated to ``max_length`` tokens."""
        token_ids, paddings = gemma_tokenize(self._tokenizer, texts, max_length or self._max_length, self._add_bos)
        if self._query_expansion:
            token_ids = np.where(paddings, token_ids, self._expansion_id)
            paddings = np.ones_like(paddings)
        return TextInput(token_ids=token_ids, paddings=paddings)

    def encode(
        self,
        params: jt.PyTree[jax.typing.ArrayLike],
        text_input: TextInput,
        rng: jax.Array | None = None,
        train: bool = False,
    ) -> EncoderOutput:
        """Encode tokens into hidden states ``[B, L, D]``.

        Args:
            params: Parameter tree of the encoder.
            text_input: Tokenized texts.
            rng: Unused.
            train: Unused.

        Returns:
            output: The hidden states of the configured layers.
        """
        del rng, train
        gemma_params = params["encoder"]
        if self._query_expansion:
            table = gemma_params["embedder"]["input_embedding"]
            table = table.at[self._expansion_id].set(params["query_expansion_token"].astype(table.dtype))
            gemma_params = {**gemma_params, "embedder": {**gemma_params["embedder"], "input_embedding": table}}
        hidden = extract_hidden_states_from_layers(
            self._model, gemma_params, text_input.token_ids, self._layer_indices, self._layer_combine
        )
        return EncoderOutput(features=hidden)


class AdaptedTextModel:
    """Wrap a text encoder with named adapters.

    The parameter tree is the tree of the encoder with an additional ``"adapters"`` subtree ``{name: ...}``.
    """

    def __init__(self, base: Gemma3TextModel, adapters: dict[str, BaseAdapter]) -> None:
        """Store the encoder and initialize the parameters of the adapters."""
        self._base = base
        self._adapters = adapters
        self._adapter_params = init_named_adapters(adapters)

    @property
    def params(self) -> dict[str, Any]:
        """The parameter tree of the encoder and the adapters."""
        return {**self._base.params, "adapters": self._adapter_params}

    def tokenize(self, texts: list[str], max_length: int | None = None) -> TextInput:
        """Tokenize texts, padded or truncated to ``max_length`` tokens."""
        return self._base.tokenize(texts, max_length=max_length)

    def encode(
        self,
        params: jt.PyTree[jax.typing.ArrayLike],
        text_input: TextInput,
        rng: jax.Array | None = None,
        train: bool = False,
    ) -> AdaptedEncoderOutput:
        """Encode text and apply all adapters.

        Args:
            params: Parameter tree of the encoder and the adapters.
            text_input: Tokenized texts.
            rng: Optional PRNG key, forwarded to the encoder.
            train: Whether to run in training mode, forwarded to the encoder.

        Returns:
            output: The embeddings of every adapter and the features of the encoder.
        """
        features = self._base.encode(params, text_input, rng, train).features
        embeddings: dict[str, Any] = {
            name: adapter.apply({"params": params["adapters"][name]}, features, token_mask=text_input.paddings)
            for name, adapter in self._adapters.items()
        }
        return AdaptedEncoderOutput(embeddings=embeddings, features=features)
