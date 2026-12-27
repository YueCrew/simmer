from __future__ import annotations

import logging
from collections.abc import Iterator
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import torch.utils.data
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from tqdm import tqdm

from simmer.eval.datasets import ClassificationDataset, Clip, EvalDataset, RetrievalDataset
from simmer.eval.metrics import dual_softmax, mean_average_precision, retrieval_metrics, top_k_accuracy
from simmer.model.inference import Embedding, SimmerModel
from simmer.video import build_video_loader, load_video

logger = logging.getLogger(__name__)

NUM_FRAMES = 16
RESOLUTION = 256


class _ClipLoader(torch.utils.data.Dataset):
    """Decode clips. A clip that cannot be decoded becomes a blank video and is marked as such."""

    def __init__(self, clips: list[Clip]) -> None:
        self.clips = clips

    def __len__(self) -> int:
        return len(self.clips)

    def __getitem__(self, index: int) -> tuple[np.ndarray, bool]:
        clip = self.clips[index]
        try:
            return load_video(clip.path, NUM_FRAMES, RESOLUTION, interval=clip.interval), True
        except Exception as exc:
            logger.warning("Cannot decode %s: %s", clip.path, exc)
            return np.zeros((NUM_FRAMES, RESOLUTION, RESOLUTION, 3), dtype=np.float32), False


def _device_shardings() -> tuple[NamedSharding, NamedSharding]:
    """Return the shardings that split a batch over the local devices and that copy an array to all of them."""
    mesh = Mesh(np.array(jax.local_devices()), ("batch",))
    return NamedSharding(mesh, P("batch")), NamedSharding(mesh, P())


def _embed_clips(
    model: SimmerModel,
    params: dict[str, Any],
    clips: list[Clip],
    batch_size: int,
    num_workers: int,
    positions_t: jax.Array | None,
) -> Iterator[tuple[Embedding, np.ndarray]]:
    """Decode and embed the clips batch by batch, so memory use does not grow with their number.

    Yields:
        video_emb: Embeddings of ``batch_size`` videos per device, copied to all devices. The last batch is padded.
        decoded: Mask over the clips of the batch, without the padding. False for clips that could not be decoded.
    """
    split, replicated = _device_shardings()
    # workers return single clips, whole batches would take too much shared memory
    loader = build_video_loader(_ClipLoader(clips), num_workers)
    video_batch = batch_size * split.mesh.size
    frames = np.zeros((video_batch, NUM_FRAMES, RESOLUTION, RESOLUTION, 3), dtype=np.float32)
    decoded = []
    for i, (clip_frames, ok) in enumerate(tqdm(loader, desc="Scoring videos")):
        frames[i % video_batch] = clip_frames
        decoded.append(ok)
        if len(decoded) == video_batch or i + 1 == len(clips):
            video_emb = model.apply_video(params, jax.device_put(frames, split), positions_t)
            yield jax.device_put(video_emb, replicated), np.array(decoded)
            decoded = []


def score_clips(
    model: SimmerModel,
    texts: list[str],
    clips: list[Clip],
    batch_size: int = 8,
    num_workers: int = 32,
    positions_t: jax.Array | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the similarity of every text to every clip, on all local devices.

    Args:
        model: The model.
        texts: Captions or class prompts.
        clips: Videos to decode.
        batch_size: Videos per device.
        num_workers: Processes that decode videos.
        positions_t: Temporal positions of the frames. Default: evenly spaced from 0 to 1, as in training.

    Returns:
        sim: ``[n_text, n_clip]`` similarities.
        decoded: ``[n_clip]`` mask, False for clips that could not be decoded.
    """
    split, replicated = _device_shardings()
    params = jax.device_put(model.params, replicated)
    # the last batch is padded, so that every batch has the same shape and is compiled once
    text_batch = 64 * split.mesh.size
    padded = texts + [""] * (-len(texts) % text_batch)
    text_emb = [
        model.apply_text(params, jax.device_put(model.tokenize(padded[i : i + text_batch]), split))
        for i in tqdm(range(0, len(padded), text_batch), desc="Embedding texts")
    ]

    sim, decoded = [], []
    for video_emb, ok in _embed_clips(model, params, clips, batch_size, num_workers, positions_t):
        scores = np.concatenate(jax.device_get([model.similarity(video_emb, t) for t in text_emb]), axis=1)
        sim.append(scores[: len(ok), : len(texts)].T)
        decoded.append(ok)
    return np.concatenate(sim, axis=1), np.concatenate(decoded)


def score_candidates(
    model: SimmerModel,
    candidates: list[list[str]],
    clips: list[Clip],
    batch_size: int = 8,
    num_workers: int = 32,
    positions_t: jax.Array | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the similarity of every clip to its own candidate texts, on all local devices.

    Args:
        model: The model.
        candidates: The candidate texts of each clip, the same number for all clips.
        clips: Videos to decode.
        batch_size: Videos per device.
        num_workers: Processes that decode videos.
        positions_t: Temporal positions of the frames. Default: evenly spaced from 0 to 1, as in training.

    Returns:
        scores: ``[n_clip, n_candidates]`` similarities.
        decoded: ``[n_clip]`` mask, False for clips that could not be decoded.
    """
    split, replicated = _device_shardings()
    params = jax.device_put(model.params, replicated)
    video_batch, n_candidates = batch_size * split.mesh.size, len(candidates[0])
    scores, decoded = [], []
    for i, (video_emb, ok) in enumerate(_embed_clips(model, params, clips, batch_size, num_workers, positions_t)):
        batch = candidates[i * video_batch : (i + 1) * video_batch]
        texts = [text for texts in batch for text in texts] + [""] * (n_candidates * (video_batch - len(batch)))
        text_emb = model.apply_text(params, jax.device_put(model.tokenize(texts), split))
        sim = np.asarray(model.similarity(video_emb, text_emb)).reshape(video_batch, video_batch, n_candidates)
        clip = np.arange(len(ok))
        scores.append(sim[clip, clip])  # the candidates of the clip itself
        decoded.append(ok)
    return np.concatenate(scores), np.concatenate(decoded)


def evaluate(model: SimmerModel, dataset: EvalDataset, batch_size: int = 8, num_workers: int = 32) -> dict[str, float]:
    """Run zero-shot retrieval, classification or multiple-choice QA.

    Args:
        model: The model.
        dataset: A dataset from ``simmer.eval.datasets``.
        batch_size: Videos per device.
        num_workers: Processes that decode videos.

    Returns:
        metrics: Recall for retrieval, top-1/5 accuracy with dual softmax for classification, mAP for multi-label
            classification, accuracy for multiple-choice QA, all in ``[0, 1]``, and ``n_missing``, the number of videos
            that could not be decoded. These count as blank videos in retrieval and are left out in the other tasks.
    """
    if isinstance(dataset, RetrievalDataset):
        sim, decoded = score_clips(model, dataset.captions, dataset.clips, batch_size, num_workers)
        return retrieval_metrics(sim, dataset.caption_clip) | {"n_missing": int((~decoded).sum())}

    # the classification and QA numbers of the paper use the frame indices 0..15 as positions, instead of 0 to 1
    positions_t = jnp.arange(NUM_FRAMES, dtype=jnp.float32)
    if isinstance(dataset, ClassificationDataset):
        prompts = [dataset.template.format(name) for name in dataset.class_names]
        sim, decoded = score_clips(model, prompts, dataset.clips, batch_size, num_workers, positions_t)
        scores, labels = sim.T[decoded], dataset.labels[decoded]
        if labels.ndim == 2:
            metrics = {"mAP": mean_average_precision(scores, labels)}
        else:
            metrics = {f"top{k}": top_k_accuracy(dual_softmax(scores), labels, k) for k in (1, 5)}
    else:
        scores, decoded = score_candidates(
            model, dataset.candidates, dataset.clips, batch_size, num_workers, positions_t
        )
        metrics = {"accuracy": top_k_accuracy(scores[decoded], dataset.answers[decoded], k=1)}
    return metrics | {"n_missing": int((~decoded).sum())}
