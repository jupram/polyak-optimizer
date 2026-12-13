"""Run or resume paired eight-minute AdamW and fractional activation Polyak trials."""

import argparse
import statistics
from pathlib import Path

import torch

from benchmark import DATA, MATCH_STEP, SETTINGS, TinyStories, run
from report import verify, write_csv
from sweep import NAME, SECONDS

METHODS = ("adamw", NAME)


def paired_rows(seed, histories):
    adam, polyak = (histories[name] for name in METHODS)
    if adam[0] != polyak[0]:
        raise ValueError(f"Initial validation mismatch for seed {seed}")
    rows = []
    for name in METHODS:
        history = histories[name]
        matched = next((h for h in history if h["step"] == MATCH_STEP), None)
        if matched is None:
            raise ValueError(f"{name} did not reach {MATCH_STEP} updates for seed {seed}")
        for budget, h in (("equal_tokens", matched), ("equal_time", history[-1])):
            rows.append(
                {
                    "seed": seed,
                    "optimizer": name,
                    "budget": budget,
                    "seconds": h["train_seconds"],
                    "steps": h["step"],
                    "tokens": h["tokens"],
                    **h["full"],
                }
            )
    return rows


def summarize_pairs(rows):
    for budget in ("equal_time", "equal_tokens"):
        scores = {
            name: {
                r["seed"]: r["ce"] for r in rows if r["optimizer"] == name and r["budget"] == budget
            }
            for name in METHODS
        }
        deltas = [scores[NAME][s] - ce for s, ce in scores["adamw"].items()]
        print(budget, "validation CE (mean +/- sample SD)")
        for label, values in [
            ("AdamW", scores["adamw"].values()),
            ("Polyak", scores[NAME].values()),
            ("Polyak - AdamW", deltas),
        ]:
            print(f"{label}: {statistics.mean(values):.6f} +/- {statistics.stdev(values):.6f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[23, 24, 25])
    parser.add_argument("--out", type=Path, default=Path("runs/paired-23-25"))
    parser.add_argument("--rescore", action="store_true", help="Re-evaluate final weights on CUDA")
    parser.add_argument("--report-only", action="store_true", help="Use completed trials only")
    args = parser.parse_args()
    if len(args.seeds) < 2 or len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        parser.error("Choose at least two distinct nonnegative seeds")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    data = TinyStories(DATA)
    rows = []
    for i, seed in enumerate(args.seeds):
        folder = args.out / f"seed-{seed}"
        if not args.report_only:
            # Alternate first position to reduce the effect of run order.
            for name in METHODS if i % 2 == 0 else reversed(METHODS):
                run(name, folder, SECONDS, data, seed=seed, resume=True)
        histories = {}
        for name in METHODS:
            histories[name], _ = verify(
                folder / name, name, SETTINGS[name], data, args.rescore, seed=seed
            )
        rows.extend(paired_rows(seed, histories))
    write_csv(args.out / "paired.csv", rows)
    summarize_pairs(rows)


if __name__ == "__main__":
    main()
