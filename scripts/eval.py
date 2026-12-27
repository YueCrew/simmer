r"""Zero-shot retrieval, classification and multiple-choice QA on the 16 datasets of the paper.

All datasets:   python scripts/eval.py simmer-b-cd --data-root /path/to/datasets
One task:       python scripts/eval.py simmer-b-cd --data-root /path/to/datasets --datasets mcqa
One dataset:    python scripts/eval.py simmer-b-cd --data-root /path/to/datasets --datasets msrvtt

``simmer/eval/datasets.py`` lists the files expected under ``<data-root>/<dataset>``. The metrics are written to
``results/<model>.json`` in percent, next to the numbers of the paper.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import jax.numpy as jnp

from simmer import load_model
from simmer.eval.datasets import DATASETS, TASKS
from simmer.eval.evaluate import evaluate

# show the progress messages of simmer, but only warnings of other libraries
logging.basicConfig(format="[%(levelname)s] %(message)s")
logging.getLogger("simmer").setLevel(logging.INFO)

PAPER = json.loads((Path(__file__).parent / "paper_results.json").read_text())


def main() -> None:
    """Evaluate a model and write the metrics."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", help="model name, such as simmer-b-cd, or path to a checkpoint directory")
    parser.add_argument("--data-root", type=Path, required=True, help="folder with one sub-folder per dataset")
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=[*TASKS, *DATASETS],
        default=list(TASKS),
        metavar="NAME",
        help="tasks (retrieval, classification, mcqa) or single datasets, default: all",
    )
    parser.add_argument("--output", type=Path, help="default: results/<model>.json")
    parser.add_argument("--batch-size", type=int, default=8, help="videos per device")
    parser.add_argument("--num-workers", type=int, default=32, help="processes that decode videos")
    args = parser.parse_args()

    name = Path(args.model).name
    output = args.output or Path("results") / f"{name}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    results = json.loads(output.read_text()) if output.exists() else {}

    model = load_model(args.model, dtype=jnp.bfloat16)
    # replace each task by its datasets
    for dataset_name in dict.fromkeys(d for name in args.datasets for d in TASKS.get(name, [name])):
        load_dataset, folder = DATASETS[dataset_name]
        dataset = load_dataset(args.data_root / folder)
        metrics = evaluate(model, dataset, args.batch_size, args.num_workers)
        n_missing = metrics.pop("n_missing")
        results[dataset_name] = {
            "metrics": {k: round(100 * v, 2) for k, v in metrics.items()},
            "paper": PAPER.get(name, {}).get(dataset_name),
            "missing_videos": n_missing,
        }
        print(dataset_name, json.dumps(results[dataset_name]))
        output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
