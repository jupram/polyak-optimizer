# Polyak Optimizer: radial amplification

Research implementation of the global rank-one preconditioned Polyak update for causal language modeling. The experiment compares the radial variant against ordinary Polyak and AdamW on TinyStories. No integer quantization or STE.

## Algorithm

For the concatenation of all active trainable weights `w` and their averaged minibatch gradients `g`:

```
g_parallel = dot(w,g) / dot(w,w) * w
d = g + (beta - 1) * g_parallel
eta = min(max_lr, alpha * max(loss - loss_floor, 0) / (dot(g,d) + eps))
w -= eta * d
```

The implementation uses a small positive denominator floor instead of adding epsilon. With positive beta, the exact denominator is nonnegative. No weight renormalization, momentum, weight decay or per-parameter optimizer state. `beta=1` reduces to ordinary Polyak; `beta=2` is the radial-amplified variant. Without clipping, flooring or epsilon effects, the first-order predicted decrease is `alpha * (loss - loss_floor)`. Actual loss decrease need not match it. The global projection includes biases and LayerNorm weights, as in the original prototype. FP32 parameters and gradients; BF16 forward autocast by default. There is one device synchronization for finite-stat checks per radial step; this is not a fused CUDA implementation. Temporary direction tensors are not persistent state.

## Windows / RTX 5090 setup

Use Python 3.11 or 3.12, a recent NVIDIA driver and a PyTorch CUDA build supporting Blackwell (`sm_120`). Example PowerShell commands (run from the repository directory):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.get_arch_list()); print(torch.ones(4,device='cuda').sum())"
```

If needed, select a newer compatible CUDA wheel at https://pytorch.org/get-started/locally/. No separate CUDA toolkit is required for the standard PyTorch wheel.

## Prepare data once

```powershell
.\.venv\Scripts\python.exe prepare.py
```

Uses https://huggingface.co/datasets/roneneldan/TinyStories, resolves the dataset revision to an immutable commit, learns a 4096-token byte-level BPE tokenizer from training stories only, and writes separate training and official validation token streams as memory-mapped uint16 files. Stories are separated by EOS; windows can span story boundaries. The cache manifest includes revision, counts and SHA256 hashes. Reuse exactly the same cache for every run. Download and preprocessing may require substantial disk space. Do not commit data or checkpoints. Use `--revision` to reproduce a specific dataset version and `--max-train-stories`/`--max-val-stories` for a small dry run in a different `--out` directory.

## Training

Default model: 6-layer pre-LN decoder-only Transformer, width 320, 5 attention heads, learned positions, tied embeddings, GELU FFN, causal SDPA, 256-token context (~8.8M parameters depending on vocabulary). Batch 32, 8,192 tokens per optimizer step. 50k steps = 409.6M sampled tokens; windows are sampled with replacement. The model size and tokenizer are new choices, so prior byte-level docstring results are not directly comparable.

Run a short smoke test first (separate output folder):

```powershell
.\.venv\Scripts\python.exe train.py --steps 20 --eval-every 10 --eval-batches 2 --out runs/smoke
```

Matched 50k comparisons, from scratch:

```powershell
.\.venv\Scripts\python.exe train.py --optimizer radial --beta 2 --steps 50000 --out runs/beta2
.\.venv\Scripts\python.exe train.py --optimizer radial --beta 1 --steps 50000 --out runs/beta1
.\.venv\Scripts\python.exe train.py --optimizer adamw --steps 50000 --out runs/adamw
```

Default radial alpha=0.1, max_lr=0.3, loss_floor=0, as in previous experiments. AdamW uses constant LR 0.001, betas=(0.9,0.95), weight decay 0.01. Also run a scheduled baseline, rather than relying only on constant LR:

```powershell
.\.venv\Scripts\python.exe train.py --optimizer adamw --lr 0.001 --schedule cosine --warmup 500 --schedule-steps 50000 --steps 50000 --out runs/adamw_cosine
```

These are starting hyperparameters, not tuned values for this larger model. Sweep alpha and max_lr on a separate tuning seed; compare beta 1,2,4,8 at matched seeds (22, 33, 44), token budgets and validation windows. If memory is tight, reduce `--batch` and use `--accum` to preserve total tokens per update, applying the same settings to all runs. `--precision fp32` disables autocast. `--tf32` optionally enables TF32 for FP32 matmuls. Default uses BF16 activations, FP32 parameters, no gradient scaling. CPU smoke tests use `--device cpu --precision fp32`.

## Resume

```powershell
.\.venv\Scripts\python.exe train.py --optimizer radial --beta 2 --steps 100000 --out runs/beta2 --resume
```

`--steps` is the total target, not additional steps. Repeat the original flags. `latest.pt` includes model, optimizer configuration/state, CPU/CUDA RNG, data sampler state, history and elapsed training time. Save is atomic; the latest checkpoint is overwritten. Keep a copy at milestone steps if wanted. Resume requires the same model, data manifest, seed, eval config, precision, torch version and schedule horizon. Only change target steps and save/log intervals (or move cache/run paths). Do not load untrusted checkpoints. Interrupted uncheckpointed progress is replayed; bitwise reproducibility across GPU kernels/software is not guaranteed.

## Metrics

Each run writes `metrics.json` and stdout logs: validation cross-entropy (nats/token), perplexity, top-1 accuracy, fixed validation token count, tokens processed, weight norm, train loss, effective LR, training throughput, radial energy fraction and LR cap fraction. Interval diagnostics refer to steps since the preceding log/eval/save flush, not the whole training run. Validation is fixed random windows from the official held-out split (not a separate final test set). Keep validation batch size and count fixed across runs. Compare at matched steps/tokens; also compare wall-clock on the same GPU. No fabricated TinyStories results are included.

```powershell
.\.venv\Scripts\python.exe compare.py runs/beta1 runs/beta2 runs/adamw runs/adamw_cosine
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Prior experiment (different corpus)

The earlier small FP32 byte-level Transformer experiment on Python docstrings reported 50k validation CE 1.60271 (ordinary Polyak), 1.57705 (beta=2), 1.51538 (AdamW). This was one seed with constant-LR AdamW; it is a motivating observation, not evidence of general superiority or a TinyStories result.
