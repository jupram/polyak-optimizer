"""Compare optimizers on TinyStories at equal training time on one CUDA GPU."""

import argparse
import csv
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from model import LM
from polyak import ActivationPolyak
from train import atomic_json

SETTINGS = {
    "adamw": {
        "lr": 0.001,
        "betas": (0.9, 0.95),
        "weight_decay": 0.01,
        "fused": True,
        "capturable": True,
    },
    "sgd": {"lr": 0.1, "momentum": 0.0, "weight_decay": 0.0, "fused": True},
    "activation-fractional": {"alpha": 0.25, "eps": 1e-3, "rho": 0.4},
}
MATCH_STEP = 38237
CTX, BATCH = 256, 32
SEED = 22
DATA = Path(__file__).resolve().parent / "data/tinystories"


class TinyStories:
    def __init__(self, path):
        manifest = (path / "manifest.json").read_bytes()
        self.digest = hashlib.sha256(manifest).hexdigest()
        meta = json.loads(manifest)
        self.vocab = meta["vocab"]
        self.splits = {}
        for key in ("train", "validation"):
            arr = np.memmap(path / f"{key}.bin", dtype="<u2", mode="r")
            if len(arr) != meta["splits"][key]["tokens"] or len(arr) <= CTX:
                raise ValueError(f"Invalid {key} cache size")
            self.splits[key] = arr
        self.offsets = np.arange(CTX + 1)

    def batch(self, split, rng):
        arr = self.splits[split]
        starts = rng.integers(0, len(arr) - CTX, size=BATCH)
        windows = arr[starts[:, None] + self.offsets].astype(np.int64)
        z = torch.from_numpy(windows).pin_memory().cuda(non_blocking=True)
        return z[:, :-1].contiguous(), z[:, 1:].contiguous()

    def validation_blocks(self):
        # Each next-token target belongs to exactly one window, including the tail.
        data = torch.from_numpy(self.splits["validation"].astype(np.int64)).cuda()
        blocks = data.unfold(0, CTX + 1, CTX)
        for b in blocks.split(BATCH):
            yield b[:, :-1].contiguous(), b[:, 1:].contiguous()
        if (data.numel() - 1) % CTX:
            b = data[len(blocks) * CTX :].unsqueeze(0)
            yield b[:, :-1], b[:, 1:]


@torch.no_grad()
def evaluate(model, data, full=False):
    model.eval()
    rng = np.random.default_rng(12345)
    batches = (
        data.validation_blocks() if full else (data.batch("validation", rng) for _ in range(32))
    )
    losses, hits = [], []
    n = 0
    for x, y in batches:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = model(x)
            loss = F.cross_entropy(z.flatten(0, 1), y.flatten(), reduction="sum")
        losses.append(loss)
        hits.append((z.argmax(-1) == y).sum())
        n += y.numel()
    if full:
        ce = torch.stack(losses).double().sum().item() / n
    else:
        ce = sum(losses).item() / n
    accuracy = torch.stack(hits).sum().item() / n
    model.train()
    return {"ce": ce, "accuracy": accuracy, "ppl": math.exp(ce) if ce < 700 else None, "targets": n}


def configuration(name, settings, seconds, data, *, seed=SEED):
    return {
        "optimizer": name,
        "settings": settings,
        "seconds": seconds,
        "seed": seed,
        "context": CTX,
        "batch": BATCH,
        "width": 320,
        "heads": 5,
        "layers": 6,
        "precision": "bf16",
        "tf32": False,
        "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(),
        "manifest": data.digest,
    }


def normalize_config(cfg):
    # Older diagonal checkpoints include a switch for the retired matrix solver.
    settings = cfg["settings"].copy()
    if settings.get("full") is False:
        del settings["full"]
    if "betas" in settings:
        settings["betas"] = tuple(settings["betas"])
    return dict(cfg, settings=settings)


def load_checkpoint(folder, cfg):
    ck = torch.load(folder / "latest.pt", map_location="cpu", weights_only=True)
    if normalize_config(ck["config"]) != cfg:
        raise ValueError(f"Checkpoint configuration mismatch in {folder}")
    groups = ck["optimizer"]["param_groups"]
    if len(groups) != 1 or any(groups[0].get(k) != v for k, v in cfg["settings"].items()):
        raise ValueError(f"Optimizer settings mismatch in {folder}")
    return ck


def run(name, root, seconds, data, *, settings=None, resume=False, seed=SEED):
    out = root / name
    out.mkdir(parents=True, exist_ok=resume)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 7000)
    model = LM(data.vocab, CTX, 320, 5, 6).cuda()
    if settings is None:
        settings = SETTINGS[name]
    activation = name == "activation-fractional"
    if activation:
        opt = ActivationPolyak(model, **settings)
    elif name == "adamw":
        opt = torch.optim.AdamW(model.parameters(), **settings)
    else:
        opt = torch.optim.SGD(model.parameters(), **settings)
    cfg = configuration(name, settings, seconds, data, seed=seed)
    print(cfg, flush=True)
    if resume and (out / "latest.pt").exists():
        ck = load_checkpoint(out, cfg)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        rng.bit_generator.state = ck["data_rng"]
        history = ck["history"]
        del ck
        print("Resuming", history[-1], flush=True)
        atomic_json(out / "metrics.json", {"config": cfg, "history": history})
    else:
        if (out / "metrics.json").exists():
            raise ValueError(f"Missing checkpoint in {out}")
        history = [{"step": 0, "tokens": 0, "train_seconds": 0.0, "fixed": evaluate(model, data)}]
        print("Initial", history[0], flush=True)
    x, y = [torch.empty((BATCH, CTX), dtype=torch.long, device="cuda") for _ in range(2)]

    def update():
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        loss.backward()
        loss = loss.detach().float()
        if activation:
            opt.step(loss)
        else:
            opt.step()
        return loss

    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    step, elapsed = history[-1]["step"], history[-1]["train_seconds"]
    start = step
    total = torch.zeros((), device="cuda")
    torch.cuda.synchronize()
    # Include sampling, warmup updates, capture and every replay in the clock.
    # Synchronize frequently near each deadline to limit overshoot to one step.
    for deadline in [*range(60, seconds, 60), seconds]:
        while elapsed < deadline:
            begin = step
            tick = time.perf_counter()
            while True:
                remaining = deadline - elapsed
                count = 64 if remaining > 1 else (4 if remaining > 0.1 else 1)
                if step:
                    count = min(count, max(1, int(remaining * step / (1.5 * elapsed))))
                if step < MATCH_STEP:
                    count = min(count, MATCH_STEP - step)
                for _ in range(count):
                    bx, by = data.batch("train", rng)
                    x.copy_(bx)
                    y.copy_(by)
                    step += 1
                    if step <= start + 10:
                        stream.wait_stream(torch.cuda.current_stream())
                        with torch.cuda.stream(stream):
                            result = update()
                        torch.cuda.current_stream().wait_stream(stream)
                    else:
                        if step == start + 11:
                            with torch.cuda.graph(graph, stream=stream):
                                result = update()
                        graph.replay()
                    total.add_(result)
                torch.cuda.synchronize()
                now = time.perf_counter()
                elapsed += now - tick
                tick = now
                if elapsed >= deadline or step == MATCH_STEP:
                    break
            row = {
                "step": step,
                "tokens": step * BATCH * CTX,
                "train_seconds": elapsed,
                "train_ce": total.item() / (step - begin),
                "fixed": evaluate(model, data),
            }
            total.zero_()
            if step == MATCH_STEP or elapsed >= seconds:
                row["full"] = evaluate(model, data, full=True)
            history.append(row)
            print(name, row, flush=True)
            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "config": cfg,
                    "history": history,
                    "data_rng": rng.bit_generator.state,
                },
                out / "latest.tmp",
            )
            os.replace(out / "latest.tmp", out / "latest.pt")
            atomic_json(out / "metrics.json", {"config": cfg, "history": history})
            torch.cuda.synchronize()
    if activation:
        opt.close()


def summarize(root):
    rows = []
    for name in SETTINGS:
        path = root / name / "metrics.json"
        if not path.exists():
            continue
        run_data = json.loads(path.read_text())
        for row in run_data["history"]:
            if "full" in row:
                rows.append(
                    dict(
                        optimizer=name,
                        seconds=row["train_seconds"],
                        steps=row["step"],
                        tokens=row["tokens"],
                        **row["full"],
                    )
                )
    if rows:
        with (root / "summary.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/comparison"))
    parser.add_argument("--resume", action="store_true", help="Continue from saved checkpoints")
    parser.add_argument("--seconds", type=int, default=480)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--optimizers", nargs="+", choices=list(SETTINGS), default=list(SETTINGS))
    args = parser.parse_args()
    if args.seconds < 1:
        parser.error("seconds must be positive")
    if args.seed < 0:
        parser.error("seed must be nonnegative")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    data = TinyStories(DATA)
    for name in args.optimizers:
        run(name, args.out, args.seconds, data, resume=args.resume, seed=args.seed)
        summarize(args.out)
