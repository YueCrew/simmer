# Simmer: A Scalable Pretraining Recipe <br> for Video-Text Encoders (NeurIPS 2026)

[Bingliang&nbsp;Zhang](https://zhangbingliang2019.github.io/)\*,
[Wenda&nbsp;Chu](https://chuwd19.github.io/)\*,
[Albert&nbsp;H.&nbsp;Li](https://alberthli.com/)\*,
[Yuan&nbsp;Sui](https://neuroscience.caltech.edu/people/yuan-sui),
[Hongkai&nbsp;Zheng](https://devzhk.github.io/),
[Sophia&nbsp;Stiles](https://sophia-stiles.github.io/),
[Kailen&nbsp;Hargenrader](https://sfp.caltech.edu/about/our-team/kailen-hargenrader-26),
[Yisong&nbsp;Yue](https://www.yisongyue.com/),
[Sabera&nbsp;Talukder](https://sabera.fyi/)<br>
\*Equal contribution

[[`Paper`](https://arxiv.org/abs/2612.44040)]
[[`Models and Data`](https://huggingface.co/collections/YueCrew/simmer-6b2d9165d9826b02a579b862)]
[[`BibTeX`](#citation)]

![Pretraining on synthetic captions, then cooldown on human captions, with multi-vector contrastive learning between a video encoder and a text encoder](assets/method.webp)

Official JAX implementation of Simmer, which trains video-text encoders with a simple recipe:

- **Pretraining:** 10M videos, each with many synthetic captions that cover different aspects and styles.
- **Cooldown:** a short last stage on 400K clips with captions sourced from humans.
- **Multi-vector matching:** each caption can match the part of the video that it describes.

## Installation

Install [pixi](https://pixi.prefix.dev/latest/installation/), then:

```sh
git clone https://github.com/YueCrew/simmer.git && cd simmer
pixi shell -e tpu
```

## Usage

```python
from simmer import load_model
from simmer.video import load_video

model = load_model("simmer-b-cd")  # downloads the weights on first use
video = model.embed_video(load_video("video.mp4")[None])  # 16 frames, 256x256
text = model.embed_text(["a man is driving a car", "a woman is cooking food in a kitchen"])
scores = model.similarity(video, text)  # [1 video, 2 captions]
```

| Size | After pretraining | R@1 | After cooldown | R@1 |
|---|---|---:|---|---:|
| Base | `simmer-b-pre` | 51.5 | `simmer-b-cd` | **57.1** |
| Large | `simmer-l-pre` | 53.9 | `simmer-l-cd` | **59.1** |
| Giant | `simmer-g-pre` | 55.2 | `simmer-g-cd` | **61.1** |

R@1 is for zero-shot retrieval, averaged over 7 datasets and both directions.

## Training

**1. Get the data.** Download our captions (46 GB and 0.6 GB):

```sh
hf download YueCrew/simmer-internvid-captions captions.jsonl \
  --repo-type dataset --local-dir data/internvid
hf download YueCrew/simmer-molmo2-captions captions.jsonl \
  --repo-type dataset --local-dir data/molmo2_cap
```

Then add the original videos, which we do not provide:

```text
data/
├── internvid/        # pretraining
│   ├── captions.jsonl
│   └── videos/<video_id>.mp4
└── molmo2_cap/       # cooldown
    ├── captions.jsonl
    └── videos/<video_id>.mp4
```

**2. Train.** Each stage is one command, with `model=b`, `l` or `g`:

```sh
python scripts/train.py pretrain model=b
python scripts/train.py cooldown model=b init=outputs/pretrain-b  # default: simmer-b-pre
```

- **Settings:** in [`configs/pretrain.yaml`](configs/pretrain.yaml) and
  [`configs/cooldown.yaml`](configs/cooldown.yaml). Change them on the command line, for example
  `data_dir=/path/to/internvid`.
- **Output:** in `outputs/pretrain-b` and `outputs/cooldown-b`, in the format of the released models.
- **Resuming:** if a run stops, run the same command again.

<details>
<summary><b>Reproducing the paper on a TPU v4-128</b></summary>
<br>

The default settings are those of the paper. All 16 hosts need the code, the environment and the data, on a local disk or a
mounted folder, and all run the same command:

```sh
gcloud compute tpus tpu-vm ssh TPU_NAME --zone=ZONE --worker=all \
  --command="cd simmer && pixi run -e tpu python scripts/train.py pretrain model=b"
```

The host that prints the progress also saves the model.

In the paper, about 1% of the captions drawn in pretraining were the original ones of InternVid, which our file does not
include. To use them too, add them to `captions.jsonl` as `short_caption`.

</details>

## Evaluation

```sh
python scripts/eval.py simmer-b-cd --data-root /path/to/datasets --datasets retrieval
python scripts/eval.py simmer-b-cd --data-root /path/to/datasets --datasets classification
python scripts/eval.py simmer-b-cd --data-root /path/to/datasets --datasets mcqa
```

These measure zero-shot retrieval in both directions, zero-shot classification and zero-shot multiple-choice QA, and
write the results, next to those of the paper, to `results/simmer-b-cd.json`. `--datasets` also takes single datasets,
such as `msrvtt`. To evaluate your own model, give its folder instead, such as `outputs/pretrain-b`.
[`simmer/eval/datasets.py`](simmer/eval/datasets.py) lists the files expected for each dataset.

<details>
<summary><b>Evaluation protocol</b></summary>
<br>

**Retrieval** (recall)

| Dataset | Split | Videos |
|---|---|---:|
| ActivityNet | val1 | 4,917 |
| DiDeMo | test (VindLU) | 1,004 |
| LSMDC | challenge 1000 | 1,000 |
| MSR-VTT | JSFusion 1k-A | 1,000 |
| MSVD | test | 670 |
| VATEX | val1 | 1,500 |
| YouCook2 | val | 3,492 clips |

**Classification** (top-1 accuracy, mAP for Charades)

| Dataset | Split | Videos | Classes |
|---|---|---:|---:|
| HMDB51 | test 1 | 1,530 | 51 |
| Kinetics-400 | val | 19,906 | 400 |
| UCF101 | test 1 | 3,783 | 101 |
| SSv2-Temporal | val | 3,371 | 18 |
| SSv2-Events | val | 4,751 | 49 |
| Charades | test | 1,863 | 157 |

**Multiple-choice QA** (accuracy)

| Dataset | Split | Questions |
|---|---|---:|
| MSR-VTT-MC | test | 2,990 |
| LSMDC-MC | test | 10,053 |
| NExT-QA | val (ATP-Hard) | 2,269 |

- **Video:** 16 evenly spaced frames, resized to 256x256 without keeping the aspect ratio. A video that cannot be decoded
  counts as a blank video in retrieval and is left out in the other tasks. We used downsampled copies of ActivityNet and
  YouCook2 (long side 480 pixels) and of Kinetics-400 (short side 480 pixels).
- **Frame positions:** 0 to 1 in retrieval, as in training, and the frame indices 0 to 15 in the other tasks.
- **Text:** 64 tokens.
- **Scores:** mean-max similarity, no reranking. Classification applies a dual softmax, except for Charades.

See the appendix of the paper for more details.

</details>

## License

- **Code:** [Apache 2.0](LICENSE).
- **Models:** Apache 2.0, except the text encoder, a modified Gemma 3 270M under the
  [Gemma Terms of Use](https://gemma.ai/resources/terms).
- **Captions:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) for our InternVid captions and
  [ODC-BY 1.0](https://opendatacommons.org/licenses/by/1-0/) for our Molmo2-Cap captions.

## Citation

```bibtex
@inproceedings{zhang2026simmer,
  title     = {Simmer: A Scalable Pretraining Recipe for Video-Text Encoders},
  author    = {Zhang, Bingliang and Chu, Wenda and Li, Albert H. and Sui, Yuan and
               Zheng, Hongkai and Stiles, Sophia and Hargenrader, Kailen and
               Yue, Yisong and Talukder, Sabera},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```
