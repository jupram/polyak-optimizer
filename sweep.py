"""Eight-minute TinyStories sweep of fractional activation Polyak."""

import argparse
import csv
import json
import math
import os
import random
import shutil
from pathlib import Path
from statistics import mean

import torch

from benchmark import (
    DATA,
    MATCH_STEP,
    SEED,
    SETTINGS,
    TinyStories,
    configuration,
    normalize_config,
    run,
)

NAME = "activation-fractional"
SECONDS = 480
GRID = [(a / 100, r / 10) for a in (10, 15, 20, 25, 30) for r in (2, 3, 4, 5)]


def directory(root, alpha, rho):
    return root / f"a{alpha:.2f}-r{rho:.1f}" / NAME


def result(folder, settings, data):
    metrics = json.loads((folder / "metrics.json").read_text())
    cfg, hist = metrics["config"], metrics["history"]
    expected = configuration(NAME, settings, SECONDS, data)
    if normalize_config(cfg) != expected:
        raise ValueError(f"Different configuration in {folder}")
    end = hist[-1]
    if not SECONDS <= end["train_seconds"] < SECONDS + 1 or not (folder / "latest.pt").is_file():
        raise ValueError(f"Incomplete run in {folder}")
    match = next((row for row in hist if row["step"] == MATCH_STEP), None)
    last = [
        next((row["fixed"]["ce"] for row in hist if t <= row["train_seconds"] < t + 1), math.nan)
        for t in (SECONDS - 120, SECONDS - 60, SECONDS)
    ]
    if not all(math.isfinite(x) for x in last):
        raise ValueError(f"Invalid final window in {folder}")
    full = end["full"]
    if full["targets"] != len(data.splits["validation"]) - 1 or not math.isfinite(full["ce"]):
        raise ValueError(f"Invalid final validation in {folder}")
    return {
        "alpha": settings["alpha"],
        "rho": settings["rho"],
        "seconds": end["train_seconds"],
        "steps": end["step"],
        "tokens": end["tokens"],
        "full_ce": full["ce"],
        "perplexity": full["ppl"],
        "accuracy": full["accuracy"],
        "ce_38237": match["full"]["ce"] if match else None,
        "fixed_last3_mean": mean(last),
        "initial_ce": hist[0]["fixed"]["ce"],
    }


def save(root, rows):
    ranked = sorted(rows, key=lambda row: row["full_ce"])
    tmp = root / "summary.tmp"
    with tmp.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=ranked[0].keys())
        writer.writeheader()
        writer.writerows(ranked)
    os.replace(tmp, root / "summary.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/activation-sweep"))
    parser.add_argument(
        "--reuse", type=Path, help="Existing fractional benchmark directory on the grid"
    )
    args = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    data = TinyStories(DATA)
    root = args.out
    root.mkdir(parents=True, exist_ok=True)
    if args.reuse:
        settings = json.loads((args.reuse / "metrics.json").read_text())["config"]["settings"]
        a, r = settings["alpha"], settings["rho"]
        if (a, r) not in GRID:
            parser.error("The benchmark is outside the sweep grid")
        dest = directory(root, a, r)
        if not dest.exists():
            result(args.reuse, dict(SETTINGS[NAME], alpha=a, rho=r), data)
            dest.mkdir(parents=True)
            for filename in ("metrics.json", "latest.pt"):
                shutil.copy2(args.reuse / filename, dest / filename)
            print("Reused", args.reuse, flush=True)
    # Mix the order to spread any throughput drift across both axes.
    order = GRID.copy()
    random.Random(SEED).shuffle(order)
    order.sort(key=lambda pair: not directory(root, *pair).exists())
    rows = []
    for a, r in order:
        folder = directory(root, a, r)
        settings = dict(SETTINGS[NAME], alpha=a, rho=r)
        metrics = folder / "metrics.json"
        if (
            not metrics.exists()
            or json.loads(metrics.read_text())["history"][-1]["train_seconds"] < SECONDS
        ):
            print(f"Starting {len(rows) + 1}/{len(order)} alpha={a} rho={r}", flush=True)
            run(NAME, folder.parent, SECONDS, data, settings=settings, resume=True)
        row = result(folder, settings, data)
        if rows and row["initial_ce"] != rows[0]["initial_ce"]:
            raise ValueError(f"Initial validation mismatch in {folder}")
        rows.append(row)
        save(root, rows)
        print(
            f"Finished {len(rows)}/{len(order)} alpha={a} rho={r} CE={row['full_ce']:.6f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
