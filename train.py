"""Train a TinyStories language model with fractional activation Polyak."""

import argparse
import hashlib
import json
import math
import os
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from model import LM
from polyak import ActivationPolyak


def atomic_json(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    os.replace(temp, path)


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    p.add_argument("--data", default="data/tinystories")
    p.add_argument("--alpha", type=float, default=0.25, help="Target fraction of minibatch loss")
    p.add_argument("--rho", type=float, default=0.4, help="Power on damped input RMS")
    p.add_argument("--out", default="runs/activation-fractional-polyak", help="Run directory")
    p.add_argument("--device", default="cuda")
    p.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    sizes = {
        "steps": 50000,
        "context": 256,
        "width": 320,
        "heads": 5,
        "layers": 6,
        "batch": 32,
        "accum": 1,
        "eval_every": 500,
        "eval_batches": 32,
        "save_every": 1000,
        "log_every": 100,
    }
    for name, default in sizes.items():
        p.add_argument("--" + name.replace("_", "-"), type=int, default=default)
    p.add_argument("--seed", type=int, default=22)
    p.add_argument("--seconds", type=float, help="Also stop at this cumulative training time")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--tf32", action="store_true", help="allow TF32 FP32 matmuls")
    a = p.parse_args(argv)
    if a.seconds is not None and (not math.isfinite(a.seconds) or a.seconds <= 0):
        p.error("seconds must be finite and positive")
    if not math.isfinite(a.alpha) or a.alpha <= 0 or not math.isfinite(a.rho) or a.rho < 0:
        p.error("alpha must be positive, rho nonnegative and both finite")
    if any(getattr(a, name) <= 0 for name in sizes) or a.width % a.heads:
        p.error("invalid dimensions or intervals")
    return a


def main():
    a = parse_args()
    device = torch.device(a.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit(
                "CUDA unavailable; install a Blackwell-capable PyTorch wheel or use --device cpu --precision fp32"
            )
        print(
            torch.cuda.get_device_name(device),
            torch.cuda.get_device_capability(device),
            torch.__version__,
            flush=True,
        )
        if a.precision == "bf16" and not torch.cuda.is_bf16_supported():
            raise SystemExit("BF16 unavailable")
    torch.set_float32_matmul_precision("high" if a.tf32 else "highest")
    if device.type == "cuda":
        torch.backends.cudnn.allow_tf32 = a.tf32
    torch.manual_seed(a.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(a.seed)
    rng = np.random.default_rng(a.seed + 7000)
    data = Path(a.data)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = (data / "manifest.json").read_bytes()
    meta = json.loads(manifest)
    splits = {
        k: np.memmap(data / f"{k}.bin", dtype="<u2", mode="r") for k in ("train", "validation")
    }
    for k, arr in splits.items():
        if len(arr) != meta["splits"][k]["tokens"] or len(arr) <= a.context:
            raise ValueError(f"Invalid {k} cache size")
    # CPU sampling uses identical seed and starts independent of optimizer/device RNG.
    offsets = np.arange(a.context + 1, dtype=np.int64)

    def batch(k, gen):
        arr = splits[k]
        starts = gen.integers(0, len(arr) - a.context, size=a.batch)
        z = torch.from_numpy(arr[starts[:, None] + offsets].astype(np.int64))
        if device.type == "cuda":
            z = z.pin_memory()
        z = z.to(device, non_blocking=device.type == "cuda")
        return z[:, :-1].contiguous(), z[:, 1:].contiguous()

    def amp():
        return (
            torch.autocast(device_type=device.type, dtype=torch.bfloat16)
            if a.precision == "bf16"
            else nullcontext()
        )

    model = LM(meta["vocab"], a.context, a.width, a.heads, a.layers).to(device)
    ps = list(model.parameters())
    cfg = {
        k: v
        for k, v in vars(a).items()
        if k
        not in (
            "steps",
            "seconds",
            "resume",
            "out",
            "data",
            "save_every",
            "log_every",
            "alpha",
            "rho",
        )
    }
    opt = ActivationPolyak(model, alpha=a.alpha, rho=a.rho)
    cfg.update(optimizer="activation-fractional", **opt.defaults)
    cfg["data_manifest_sha256"] = hashlib.sha256(manifest).hexdigest()
    cfg["params"] = sum(x.numel() for x in ps)
    cfg["torch_version"] = str(torch.__version__)
    ck = out / "latest.pt"
    history = []
    start = 0
    elapsed = 0.0
    if a.resume:
        if not ck.exists():
            raise SystemExit("No checkpoint to resume")
        # Only load local, trusted checkpoints.
        state = torch.load(ck, map_location="cpu", weights_only=True)
        if state["config"] != cfg or state["optimizer"] != opt.state_dict():
            raise ValueError("Checkpoint configuration, data or optimizer mismatch")
        model.load_state_dict(state["model"])
        start, history, elapsed = state["step"], state["history"], state["elapsed"]
        rng.bit_generator.state = state["data_rng"]
        torch.set_rng_state(state["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        if a.steps <= start:
            raise SystemExit("Requested steps must exceed checkpoint step")
        if a.seconds is not None and elapsed >= a.seconds:
            raise SystemExit("Checkpoint already reached the training time limit")
        del state
    elif ck.exists() or (out / "metrics.json").exists():
        raise SystemExit("Run directory already exists; use --resume or a new --out")

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    @torch.no_grad()
    def evaluate():
        model.eval()
        gen = np.random.default_rng(12345)
        loss = torch.zeros((), device=device)
        correct = torch.zeros((), device=device)
        n = 0
        for _ in range(a.eval_batches):
            x, y = batch("validation", gen)
            with amp():
                z = model(x)
                ce = F.cross_entropy(z.flatten(0, 1), y.flatten(), reduction="sum")
            loss += ce.float()
            correct += (z.argmax(-1) == y).sum()
            n += y.numel()
        model.train()
        ce = float(loss) / n
        return {
            "val_ce": ce,
            "val_ppl": math.exp(ce),
            "val_accuracy": float(correct) / n,
            "val_tokens": n,
            "weight_norm": float(torch.stack([p.square().sum() for p in ps]).sum().sqrt()),
        }

    def save(step):
        state = {
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "config": cfg,
            "step": step,
            "history": history,
            "elapsed": elapsed,
            "data_rng": rng.bit_generator.state,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
        }
        tmp = out / "latest.tmp"
        torch.save(state, tmp)
        os.replace(tmp, ck)
        atomic_json(
            out / "metrics.json", {"config": cfg, "history": history, "checkpoint_step": step}
        )

    def record(step, extra):
        row = dict(
            step=step,
            tokens=step * a.batch * a.context * a.accum,
            train_seconds=elapsed,
            **evaluate(),
            **extra,
        )
        history.append(row)
        print(json.dumps(row), flush=True)
        atomic_json(out / "metrics.json", {"config": cfg, "history": history})

    if start == 0:
        record(0, {})
        if a.seconds is None:
            save(0)
    print("config", json.dumps(cfg), flush=True)

    stats = []
    sync()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    tick = time.perf_counter()
    for step in range(start + 1, a.steps + 1):
        opt.zero_grad(set_to_none=True)
        total = torch.zeros((), device=device)
        for _ in range(a.accum):
            x, y = batch("train", rng)
            with amp():
                loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten()) / a.accum
            loss.backward()
            total += loss.detach().float()
        step_stats = opt.step(total)
        stats.append(torch.stack([total, step_stats["lr"]]))
        done = step == a.steps
        if a.seconds is not None:
            # Count completed updates, excluding validation and checkpoint I/O.
            sync()
            done = done or elapsed + (time.perf_counter() - tick) >= a.seconds
        log = step % a.log_every == 0 or (a.seconds is not None and step == start + 1)
        ev = step % a.eval_every == 0 or done
        sv = step % a.save_every == 0 or done or (a.seconds is None and ev)
        if log or ev or sv:
            sync()
            dt = time.perf_counter() - tick
            elapsed += dt
            vals = torch.stack(stats)
            means = vals.mean(0).tolist()
            med = float(vals[:, 1].median())
            count = len(stats)
            stats.clear()
            extra = {
                "train_ce": means[0],
                "lr_mean": means[1],
                "lr_median": med,
                "tokens_per_second": count * a.batch * a.context * a.accum / max(dt, 1e-9),
            }
            if device.type == "cuda":
                extra.update(
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
                )
            if log:
                print(json.dumps(dict(step=step, train_seconds=elapsed, **extra)), flush=True)
            if ev:
                record(step, extra)
            if sv:
                save(step)
            if done:
                break
            sync()
            tick = time.perf_counter()
    opt.close()
    print("Completed", step, "steps", flush=True)


if __name__ == "__main__":
    main()
