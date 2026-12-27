from __future__ import annotations

import jaxtyping as jt
import numpy as np


def _check_finite(scores: np.ndarray) -> None:
    if not np.isfinite(scores).all():
        raise ValueError("The scores contain non-finite values (NaN/Inf)")


def retrieval_metrics(
    sim: jt.Float[np.ndarray, "n_text n_video"],
    text_video: jt.Int[np.ndarray, " n_text"],
    ks: tuple[int, ...] = (1, 5, 10),
) -> dict[str, float]:
    """Compute text-to-video and video-to-text recall@k.

    A video can have several captions. Text-to-video ranks the one correct video of each caption, video-to-text takes
    the best-ranked correct caption of each video.

    Args:
        sim: Similarity of every caption to every video.
        text_video: Index of the correct video of each caption.
        ks: Recall cutoffs.

    Returns:
        metrics: ``t2v_r@{k}`` and ``v2t_r@{k}`` in ``[0, 1]``.
    """
    _check_finite(sim)
    videos = np.argsort(-sim, axis=1, kind="stable")  # [n_text, n_video], best video first
    t2v_rank = (videos == text_video[:, None]).argmax(axis=1)
    texts = np.argsort(-sim.T, axis=1, kind="stable")  # [n_video, n_text], best caption first
    v2t_rank = (text_video[texts] == np.arange(sim.shape[1])[:, None]).argmax(axis=1)
    return {f"{name}_r@{k}": float((r < k).mean()) for name, r in (("t2v", t2v_rank), ("v2t", v2t_rank)) for k in ks}


def top_k_accuracy(
    scores: jt.Float[np.ndarray, "n_video n_class"], labels: jt.Int[np.ndarray, " n_video"], k: int
) -> float:
    """Return the fraction of videos whose class is among the ``k`` best-scored ones."""
    _check_finite(scores)
    top = np.argsort(-scores, axis=1, kind="stable")[:, :k]
    return float((top == labels[:, None]).any(axis=1).mean())


def mean_average_precision(
    scores: jt.Float[np.ndarray, "n_video n_class"], labels: jt.Int[np.ndarray, "n_video n_class"]
) -> float:
    """Return the average precision of each class, averaged over the classes with at least one positive video."""
    _check_finite(scores)
    order = np.argsort(-scores, axis=0, kind="stable")
    hits = np.take_along_axis(labels, order, axis=0).astype(np.float64)  # [n_video, n_class], best video first
    precision = np.cumsum(hits, axis=0) / np.arange(1, len(hits) + 1)[:, None]
    n_positive = hits.sum(axis=0)
    present = n_positive > 0
    return float(((precision * hits).sum(axis=0)[present] / n_positive[present]).mean())


def dual_softmax(scores: jt.Float[np.ndarray, "n_video n_class"]) -> jt.Float[np.ndarray, "n_video n_class"]:
    """Reweight the scores of each class by their softmax over all videos."""
    exp = np.exp(scores - scores.max(axis=0, keepdims=True))
    return scores * (exp / exp.sum(axis=0, keepdims=True))
