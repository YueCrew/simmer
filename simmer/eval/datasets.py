"""The 16 zero-shot evaluation datasets.

Each function reads the annotations under ``root`` and returns the clips to decode with their captions, labels or
answers. The expected files are listed in each docstring. All videos live under ``<root>/videos``.
"""

from __future__ import annotations

import csv
import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from simmer.data.pretext import pre_text


@dataclass
class Clip:
    """A video file, or the ``(start, end)`` seconds of one."""

    path: Path
    interval: tuple[float, float] | None = None


@dataclass
class RetrievalDataset:
    """Clips and captions. ``caption_clip[i]`` is the index of the clip that caption ``i`` describes."""

    clips: list[Clip]
    captions: list[str]
    caption_clip: np.ndarray


@dataclass
class ClassificationDataset:
    """Clips and classes.

    ``labels`` is ``[n_clips]`` class indices, or a ``[n_clips, n_classes]`` 0/1 matrix if a clip can have several
    classes. ``template`` turns a class name into a prompt.
    """

    clips: list[Clip]
    class_names: list[str]
    labels: np.ndarray
    template: str


@dataclass
class MultipleChoiceDataset:
    """Clips with candidate texts. ``candidates[i][answers[i]]`` is the correct candidate of clip ``i``.

    A video with several questions appears once per question.
    """

    clips: list[Clip]
    candidates: list[list[str]]
    answers: np.ndarray


type EvalDataset = RetrievalDataset | ClassificationDataset | MultipleChoiceDataset

DOING_TEMPLATE = "A demonstration of someone doing {}."
ACTION_TEMPLATE = "A demonstration of the action: {}."


def _one_to_one(clips: list[Clip], captions: list[str]) -> RetrievalDataset:
    return RetrievalDataset(clips, captions, np.arange(len(clips)))


def _one_to_many(clips: list[Clip], captions_per_clip: list[list[str]]) -> RetrievalDataset:
    captions = [caption for captions in captions_per_clip for caption in captions]
    return RetrievalDataset(clips, captions, np.repeat(np.arange(len(clips)), [len(c) for c in captions_per_clip]))


# ---------------------------------------------------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------------------------------------------------


def activitynet(root: Path) -> RetrievalDataset:
    """ActivityNet Captions, val1 split: 4,917 videos, all sentences of a video joined into one normalized paragraph.

    Files: ``val_ids.json``, ``val.json``, ``videos/train_val/<id>.mp4``.
    """
    annotations = json.loads((root / "val.json").read_text())
    ids = [i for i in json.loads((root / "val_ids.json").read_text()) if i in annotations]
    clips = [Clip(root / f"videos/train_val/{i}.mp4") for i in ids]
    return _one_to_one(clips, [pre_text(" ".join(annotations[i]["sentences"])) for i in ids])


def didemo(root: Path) -> RetrievalDataset:
    """DiDeMo, VindLU test split: 1,004 videos (first 30 s), all captions of a video joined into one paragraph.

    Files: ``didemo_test_vindlu.json``, ``videos/<name>.mp4``.
    """
    items = json.loads((root / "didemo_test_vindlu.json").read_text())
    names = [Path(item["video"]).with_suffix(".mp4").name.replace("..", ".") for item in items]
    clips = [Clip(root / "videos" / name, (0.0, 30.0)) for name in names]
    return _one_to_one(clips, [" ".join(item["caption"]) for item in items])


def lsmdc(root: Path) -> RetrievalDataset:
    """LSMDC, 1,000-clip retrieval challenge, normalized captions.

    Files: ``LSMDC16_challenge_1000_publictect.csv``, ``videos/<movie>/<clip>.avi``.
    """
    lines = (root / "LSMDC16_challenge_1000_publictect.csv").read_text().splitlines()
    rows = [line.split("\t") for line in lines]
    # a clip id is "<movie>_<start>-<end>"
    clips = [Clip(root / "videos" / row[0].rsplit("_", 1)[0] / f"{row[0]}.avi") for row in rows]
    return _one_to_one(clips, [pre_text(row[5]) for row in rows])


def msrvtt(root: Path) -> RetrievalDataset:
    """MSR-VTT, JSFusion 1k-A test split: 1,000 videos with one caption each.

    Files: ``MSRVTT_JSFUSION_test.csv``, ``videos/<id>.mp4``.
    """
    with open(root / "MSRVTT_JSFUSION_test.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    clips = [Clip(root / f"videos/{row['video_id']}.mp4") for row in rows]
    return _one_to_one(clips, [row["sentence"] for row in rows])


def msvd(root: Path) -> RetrievalDataset:
    """MSVD test split: 670 videos with about 40 captions each.

    Files: ``msvd_test.json``, ``videos/<name>.avi``.
    """
    items = json.loads((root / "msvd_test.json").read_text())
    clips = [Clip((root / "videos" / item["video"]).with_suffix(".avi")) for item in items]
    return _one_to_many(clips, [item["caption"] for item in items])


def vatex(root: Path) -> RetrievalDataset:
    """VATEX, 1,500 of the 3,000 validation videos with 10 English captions each.

    Files: ``test_list.txt``, ``vatex_validation_v1.0.json``, ``videos/val/<id>.mp4``.
    """
    items = json.loads((root / "vatex_validation_v1.0.json").read_text())
    captions = {item["videoID"]: item["enCap"] for item in items}
    ids = sorted((root / "test_list.txt").read_text().split())
    return _one_to_many([Clip(root / f"videos/val/{i}.mp4") for i in ids], [captions[i] for i in ids])


def youcook2(root: Path) -> RetrievalDataset:
    """YouCook2 validation split: 3,492 clips with one caption each.

    Files: ``youcookii_annotations_trainval.json``, ``videos/validation/<recipe>/<id>.mp4``.
    """
    database = json.loads((root / "youcookii_annotations_trainval.json").read_text())["database"]
    clips, captions = [], []
    for video_id, video in database.items():
        if video["subset"] != "validation":
            continue
        path = root / f"videos/validation/{video['recipe_type']}/{video_id}.mp4"
        for segment in video["annotations"]:
            if segment["sentence"]:
                start, end = segment["segment"]
                clips.append(Clip(path, (float(start), float(end))))
                captions.append(segment["sentence"])
    return _one_to_one(clips, captions)


# ---------------------------------------------------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------------------------------------------------


def hmdb51(root: Path) -> ClassificationDataset:
    """HMDB51 test split 1: 1,530 clips, 51 classes.

    Files: ``splits/<class>_test_split1.txt``, ``videos/<class>/<name>.avi``.
    """
    clips, labels = [], []
    suffix = "_test_split1.txt"
    folders = sorted(path.name.removesuffix(suffix) for path in (root / "splits").glob("*" + suffix))
    for label, folder in enumerate(folders):
        for line in (root / "splits" / (folder + suffix)).read_text().splitlines():
            name, tag = line.split()
            if tag == "2":  # 0: unused, 1: train, 2: test
                clips.append(Clip(root / "videos" / folder / name))
                labels.append(label)
    return ClassificationDataset(clips, [f.replace("_", " ") for f in folders], np.array(labels), DOING_TEMPLATE)


def k400(root: Path) -> ClassificationDataset:
    """Kinetics-400 validation split, 400 classes.

    Files: ``labels/val.csv``, ``videos/val/<youtube_id>_<start>_<end>.mp4``.
    """
    with open(root / "labels/val.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    # the csv can repeat a clip
    label_of = {(r["youtube_id"], int(r["time_start"]), int(r["time_end"])): r["label"].strip('" ') for r in rows}
    class_names = sorted(set(label_of.values()))
    clips = [Clip(root / f"videos/val/{i}_{start:06d}_{end:06d}.mp4") for i, start, end in label_of]
    labels = np.array([class_names.index(label) for label in label_of.values()])
    return ClassificationDataset(clips, class_names, labels, DOING_TEMPLATE)


def ucf101(root: Path) -> ClassificationDataset:
    """UCF101 test split 1: 3,783 clips, 101 classes.

    Files: ``labels/classInd.txt``, ``labels/testlist01.txt``, ``videos/<class>/<name>.avi``.
    """
    folders = [line.split()[1] for line in (root / "labels/classInd.txt").read_text().splitlines()]
    paths = (root / "labels/testlist01.txt").read_text().split()
    labels = np.array([folders.index(path.split("/")[0]) for path in paths])
    # "ApplyEyeMakeup" -> "apply eye makeup"
    class_names = [re.sub(r"(?<=[a-z])(?=[A-Z])", " ", folder).lower() for folder in folders]
    return ClassificationDataset([Clip(root / "videos" / p) for p in paths], class_names, labels, DOING_TEMPLATE)


def _ssv2_subset(root: Path, class_ids: list[int]) -> ClassificationDataset:
    """The Something-Something V2 validation clips whose class is in ``class_ids``."""
    names = {int(i): name for name, i in json.loads((root / "labels/labels.json").read_text()).items()}
    class_names = [names[i] for i in class_ids]
    clips, labels = [], []
    for item in json.loads((root / "labels/validation.json").read_text()):
        name = re.sub(r"[\[\]]", "", item["template"])
        if name in class_names:
            clips.append(Clip(root / f"videos/{item['id']}.webm"))
            labels.append(class_names.index(name))
    return ClassificationDataset(clips, class_names, np.array(labels), ACTION_TEMPLATE)


SSV2_TEMPORAL_CLASSES = [0, 6, 27, 28, 29, 31, 32, 36, 37, 38, 40, 41, 42, 44, 84, 145, 164, 171]
# fmt: off
SSV2_EVENTS_CLASSES = [
    2, 3, 22, 23, 25, 34, 35, 38, 39, 53, 54, 55, 57, 58, 60, 68, 69, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82,
    83, 84, 90, 92, 97, 99, 100, 114, 121, 129, 130, 131, 133, 153, 157, 159, 160, 165, 167, 168,
]
# fmt: on


def ssv2_temporal(root: Path) -> ClassificationDataset:
    """SSv2-Temporal: the 18 temporal classes of Sevilla-Lara et al. (2021), from the SSv2 validation split.

    Files: ``labels/labels.json``, ``labels/validation.json``, ``videos/<id>.webm``.
    """
    return _ssv2_subset(root, SSV2_TEMPORAL_CLASSES)


def ssv2_events(root: Path) -> ClassificationDataset:
    """SSv2-Events: the 49 event classes of Bagad et al. (2023), from the SSv2 validation split.

    Files: same as ``ssv2_temporal``.
    """
    return _ssv2_subset(root, SSV2_EVENTS_CLASSES)


def charades(root: Path) -> ClassificationDataset:
    """Charades test split: 1,863 videos, 157 classes, several classes per video.

    The few videos without any class count as negatives for every class, as in the official evaluation.

    Files: ``annotations/Charades_v1_classes.txt``, ``annotations/Charades_v1_test.csv``, ``videos/<id>.mp4``.
    """
    lines = (root / "annotations/Charades_v1_classes.txt").read_text().splitlines()
    class_names = [line.split(" ", 1)[1].strip() for line in lines]  # "c000 Holding some clothes"
    with open(root / "annotations/Charades_v1_test.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    labels = np.zeros((len(rows), len(class_names)), dtype=np.int64)
    for i, row in enumerate(rows):
        for action in filter(None, row["actions"].split(";")):  # "c092 11.90 21.20;c147 0.00 12.60"
            labels[i, int(action.split()[0][1:])] = 1
    return ClassificationDataset(
        [Clip(root / f"videos/{row['id']}.mp4") for row in rows], class_names, labels, ACTION_TEMPLATE
    )


# ---------------------------------------------------------------------------------------------------------------------
# Multiple-choice QA
# ---------------------------------------------------------------------------------------------------------------------


def msrvtt_mc(root: Path) -> MultipleChoiceDataset:
    """MSR-VTT-MC: the 2,990 videos of the full test split, 5 candidate captions each.

    Files: ``msrvtt_mc_test.json``, ``videos/<id>.mp4``.
    """
    items = json.loads((root / "msrvtt_mc_test.json").read_text())
    clips = [Clip(root / "videos" / item["video"]) for item in items]
    return MultipleChoiceDataset(clips, [item["caption"] for item in items], np.array([i["answer"] for i in items]))


def lsmdc_mc(root: Path) -> MultipleChoiceDataset:
    """LSMDC-MC test split: 10,053 clips, 5 normalized candidate captions each.

    Files: ``LSMDC16_multiple_choice_test_randomized.csv``, ``videos/<movie>/<clip>.avi``.
    """
    lines = (root / "LSMDC16_multiple_choice_test_randomized.csv").read_text().splitlines()
    rows = [line.split("\t") for line in lines]  # clip id, 4 timestamps, 5 candidates, answer from 1 to 5
    clips = [Clip(root / "videos" / row[0].rsplit("_", 1)[0] / f"{row[0]}.avi") for row in rows]
    candidates = [[pre_text(text) for text in row[5:10]] for row in rows]
    return MultipleChoiceDataset(clips, candidates, np.array([int(row[10]) - 1 for row in rows]))


def nextqa_atp_hard(root: Path) -> MultipleChoiceDataset:
    """NExT-QA, ATP-Hard subset of Buch et al. (2022): 2,269 validation questions on 559 videos, 5 answers each.

    A candidate is the question followed by one of its answers.

    Files: ``val.csv``, ``atp-hard-ct4.txt``, ``map_vid_vidorID.json``, ``videos/<folder>/<id>.mp4``.
    """
    with open(root / "val.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    rows = [rows[i] for i in sorted({int(i) for i in (root / "atp-hard-ct4.txt").read_text().split()})]
    video_path = json.loads((root / "map_vid_vidorID.json").read_text())  # "2909445186" -> "0101/2909445186"
    clips = [Clip(root / f"videos/{video_path[row['video']]}.mp4") for row in rows]
    candidates = [[f"{row['question']} {row[f'a{i}']}" for i in range(5)] for row in rows]
    return MultipleChoiceDataset(clips, candidates, np.array([int(row["answer"]) for row in rows]))


# task -> dataset name -> (loader, folder under the data root)
TASKS: dict[str, dict[str, tuple[Callable[[Path], EvalDataset], str]]] = {
    "retrieval": {
        "activitynet": (activitynet, "activitynet"),
        "didemo": (didemo, "didemo"),
        "lsmdc": (lsmdc, "lsmdc"),
        "msrvtt": (msrvtt, "msrvtt"),
        "msvd": (msvd, "msvd"),
        "vatex": (vatex, "vatex"),
        "youcook2": (youcook2, "youcook2"),
    },
    "classification": {
        "hmdb51": (hmdb51, "hmdb51"),
        "k400": (k400, "k400"),
        "ucf101": (ucf101, "ucf101"),
        "ssv2_temporal": (ssv2_temporal, "ssv2"),
        "ssv2_events": (ssv2_events, "ssv2"),
        "charades": (charades, "charades"),
    },
    "mcqa": {
        "msrvtt_mc": (msrvtt_mc, "msrvtt"),
        "lsmdc_mc": (lsmdc_mc, "lsmdc"),
        "nextqa_atp_hard": (nextqa_atp_hard, "nextqa"),
    },
}
DATASETS = {name: entry for datasets in TASKS.values() for name, entry in datasets.items()}
