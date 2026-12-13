"""Verify sweep and baseline checkpoints, then export the tables behind the paper."""

import argparse
import csv
import itertools
import json
import math
from pathlib import Path

import numpy as np
import torch

from benchmark import (
    BATCH,
    CTX,
    DATA,
    MATCH_STEP,
    SEED,
    SETTINGS,
    TinyStories,
    configuration,
    evaluate,
    load_checkpoint,
    normalize_config,
)
from model import LM
from sweep import GRID, NAME, SECONDS, directory, result


def verify(folder, name, settings, data, rescore, *, seed=SEED):
    cfg = configuration(name, settings, SECONDS, data, seed=seed)
    ck = load_checkpoint(folder, cfg)
    hist = ck["history"]
    metrics = json.loads((folder / "metrics.json").read_text())
    if normalize_config(metrics["config"]) != cfg or metrics["history"] != hist:
        raise ValueError(f"Checkpoint and configuration mismatch in {folder}")
    if not all(torch.isfinite(t).all() for t in ck["model"].values()):
        raise ValueError(f"Nonfinite parameters in {folder}")
    if not SECONDS <= hist[-1]["train_seconds"] < SECONDS + 1:
        raise ValueError(f"Incomplete run in {folder}")
    if any(a["step"] >= b["step"] for a, b in itertools.pairwise(hist)):
        raise ValueError(f"Out-of-order steps in {folder}")
    if not all(
        any(t <= h["train_seconds"] < t + 1 for h in hist) for t in range(0, SECONDS + 1, 60)
    ):
        raise ValueError(f"Missing minute checkpoint in {folder}")
    if any(
        h["full"]["targets"] != len(data.splits["validation"]) - 1
        or not math.isfinite(h["full"]["ce"])
        for h in hist
        if h["step"] == MATCH_STEP or h is hist[-1]
    ):
        raise ValueError(f"Invalid validation in {folder}")
    if any(
        h["tokens"] != h["step"] * CTX * BATCH or not math.isfinite(h["fixed"]["ce"]) for h in hist
    ):
        raise ValueError(f"Invalid history in {folder}")
    # Reproduce the exact sequence of random starts without loading any windows.
    rng = np.random.default_rng(seed + 7000)
    rng.integers(0, len(data.splits["train"]) - CTX, size=(hist[-1]["step"], BATCH))
    if rng.bit_generator.state != ck["data_rng"]:
        raise ValueError(f"Sampler state mismatch in {folder}")
    if rescore:
        model = LM(data.vocab, CTX, 320, 5, 6)
        model.load_state_dict(ck["model"])
        scores = evaluate(model.cuda(), data, full=True)
        if not all(math.isclose(v, hist[-1]["full"][k], rel_tol=1e-6) for k, v in scores.items()):
            raise ValueError(f"Rescore mismatch in {folder}")
    state_bytes = sum(
        t.numel() * t.element_size()
        for group in ck["optimizer"]["state"].values()
        for t in group.values()
        if torch.is_tensor(t)
    )
    print(f"Verified {folder}  CE {hist[-1]['full']['ce']:.6f}", flush=True)
    return hist, state_bytes


@torch.no_grad()
def input_scales(folder, data):
    """Probe the selected checkpoint in FP32 on the first validation windows."""
    ck = torch.load(folder / "latest.pt", weights_only=True, map_location="cpu")
    settings = ck["config"]["settings"]
    model = LM(data.vocab, CTX, 320, 5, 6).eval()
    model.load_state_dict(ck["model"])
    rows = []
    names = {layer: name for name, layer in model.named_modules()}

    def observe(layer, args):
        x = args[0].reshape(-1, layer.in_features)
        rms = (x.square().mean(0) + settings["eps"]).sqrt()
        lo, hi = torch.quantile(rms, torch.tensor([0.1, 0.9])).tolist()
        rows.append(
            {
                "layer": names[layer],
                "rms_p10": lo,
                "rms_p90": hi,
                "rms_ratio": hi / lo,
                "cost_ratio": (hi / lo) ** settings["rho"],
                "cost_ratio_rho2": (hi / lo) ** 2,
            }
        )

    handles = [
        m.register_forward_pre_hook(observe) for m in names if isinstance(m, torch.nn.Linear)
    ]
    tokens = data.splits["validation"][: BATCH * CTX].astype(np.int64)
    model(torch.from_numpy(tokens).reshape(BATCH, CTX))
    for handle in handles:
        handle.remove()
    return rows


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sweep", type=Path, default=Path("runs/activation-sweep"))
    p.add_argument("--baselines", type=Path, default=Path("runs/comparison"))
    p.add_argument("--out", type=Path, default=Path("runs/report"))
    p.add_argument(
        "--rescore", action="store_true", help="Re-evaluate each final checkpoint on CUDA"
    )
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    data = TinyStories(DATA)
    grid = []
    runs = {}
    for a, r in GRID:
        folder = directory(args.sweep, a, r)
        settings = dict(SETTINGS[NAME], alpha=a, rho=r)
        grid.append(result(folder, settings, data))
        runs[a, r] = verify(folder, NAME, settings, data, args.rescore)
    grid.sort(key=lambda row: row["full_ce"])
    best = grid[0]
    comparison = {
        n: verify(args.baselines / n, n, SETTINGS[n], data, args.rescore) for n in ("sgd", "adamw")
    }
    comparison[NAME] = runs[best["alpha"], best["rho"]]
    initial = comparison[NAME][0][0]
    if any(h[0] != initial for h, _ in [*runs.values(), *comparison.values()]):
        raise ValueError("Initial validation mismatch")
    curves, endpoints = [], []
    for name, (history, state_bytes) in comparison.items():
        for row in history:
            base = {
                "optimizer": name,
                "seconds": row["train_seconds"],
                "steps": row["step"],
                "tokens": row["tokens"],
            }
            curves.append(dict(**base, **row["fixed"]))
            if row["step"] == MATCH_STEP or row is history[-1]:
                endpoints.append(dict(**base, **row["full"], state_bytes=state_bytes))
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "sweep.csv", grid)
    write_csv(args.out / "curves.csv", curves)
    write_csv(args.out / "comparison.csv", endpoints)
    winner = directory(args.sweep, best["alpha"], best["rho"])
    write_csv(args.out / "input_scales.csv", input_scales(winner, data))


if __name__ == "__main__":
    main()
