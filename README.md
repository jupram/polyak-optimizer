# Global Polyak

Train a TinyStories language model with one global Polyak step size. The defaults are a fixed alpha of 0.1, a maximum learning rate of 0.3 and a loss floor of 0.

## Update

Compute the squared norm of the averaged minibatch gradient `g` across all parameters with gradients. Tied weights count once. Every parameter uses the same step size.

```
gap = max(loss - loss_floor, 0)
eta = min(max_lr, alpha * gap / max(dot(g,g), eps))
w -= eta * g
```

The optimizer keeps no per-parameter state. Each step uses the averaged loss and gradients from the training batch.

### Relative Polyak

Relative Polyak minimizes `sum(dw² / (w² + relative_eps)^(p/2))` for a given first-order loss decrease. Every trainable scalar with a gradient participates, including embeddings, biases and LayerNorm scales. The metric is evaluated at the current weights.

```
d = (w² + relative_eps)^(p/2) * g
gap = max(loss - loss_floor, 0)
eta = alpha * gap / dot(g, d)
w -= eta * d
```

Use `--relative-eps 1e-6` for the original relative metric (p = 2). Use `--relative-power 0.5` for fractional Relative Polyak. It takes the fourth root of `w² + relative_eps`. For equal gradients at weights 1 and 0.02, the update ratio drops from about 2,494 to 7.07. Setting p = 0 gives the unweighted gradient direction.

There is one global dot product. A zero denominator skips the update. The positive epsilon lets zero weights move and sets the scale below which the metric is nearly constant. At the default `1e-6`, that transition is around `|w| = 0.001`.

Relative Polyak leaves the multiplier uncapped by default. An explicit `--max-lr` limits it. With a positive denominator and no clipping, `g · dw = -alpha * gap` predicts the change in loss under a linear approximation. The measured loss can increase. The direction is temporary and there are no running statistics.

### Optional SinkGD direction

Set `--sinkgd-iters 5` to use five rounds of [SinkGD row and column normalization](https://arxiv.org/pdf/2502.06742#page=6) before the global Polyak update. The default of zero keeps plain Polyak.

Each round divides every row of a gradient matrix by its root mean square (RMS), then does the same for each column. The transform includes embeddings. For higher-dimensional tensors, the first dimension indexes rows and the remaining dimensions form columns. Bias and LayerNorm vectors are divided by their own RMS once. Every RMS divisor is floored at `eps` so zero rows, columns and vectors stay zero.

```
d = normalized direction from g
gap = max(loss - loss_floor, 0)
eta = min(max_lr, alpha * gap / (dot(g,d) + eps))
w -= eta * d
```

The dot product sums over all active parameters using the original gradients. Normalization preserves signs, so the dot product is nonnegative. Without clipping and with negligible epsilon, the first-order predicted loss decrease is `alpha * gap`. The actual loss can differ. The direction is temporary, the gradients remain unchanged, and the optimizer stores no running moments.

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

The default model has six pre-LN Transformer blocks, width 320, five attention heads, learned positions, tied embeddings and a 256-token context. Each update uses 32 windows sampled with replacement. At 50,000 updates this amounts to 409.6M training tokens. Parameters and gradients use FP32 with BF16 autocast for the forward pass.

Start a 50,000-step run with the defaults. Checkpoints and metrics go to `runs/polyak`.

```powershell
.\.venv\Scripts\python.exe train.py
```

Train with Relative Polyak and write checkpoints to `runs/relative`. The equivalent Python optimizer is `RelativePolyak(model.parameters(), alpha=0.1, eps=1e-6)` from `polyak.py`.

```powershell
.\.venv\Scripts\python.exe train.py --relative-eps 1e-6
```

Train with fractional Relative Polyak and write checkpoints to `runs/relative-p0.5`. The Python equivalent is `RelativePolyak(model.parameters(), power=0.5)`.

```powershell
.\.venv\Scripts\python.exe train.py --relative-power 0.5
```

To use the optimizer settings from the 10-minute TinyStories experiment, set a fixed alpha of 0.20 and a fixed power of 0.5. This example matches the run's 37,972 updates. Elapsed time depends on the hardware and training loop.

```powershell
.\.venv\Scripts\python.exe train.py --relative-power 0.5 --relative-eps 1e-6 --alpha 0.20 --steps 37972 --seed 22 --out runs/relative-p0.5-alpha0.20
```

### Inverse quadratic decay

To keep the relative exponent fixed at 0.5 and decay the predicted loss fraction, run

```powershell
.\.venv\Scripts\python.exe train.py --relative-power 0.5 --alpha 0.1 --alpha-tau 20000
```

The fraction follows `alpha(t) = alpha0 / (1 + (t / alpha_tau)^2)` for `t` completed updates. With these settings it starts at 0.1, reaches 0.05 after 20,000 updates and 0.02 after 40,000. The logged `alpha` is the value used for the last update of each interval. Omit `--alpha-tau` to keep alpha constant. In Python, use `RelativePolyak(model.parameters(), power=0.5, alpha_tau=20000)` with `opt.step(loss, completed_steps=t)`.

The exponent has a separate schedule.

To start at `p = 0.5` and halve the exponent after 20,000 completed updates, run

```powershell
.\.venv\Scripts\python.exe train.py --relative-tau 20000
```

This uses `p(t) = p0 / (1 + (t / tau)^2)`, where `t` counts completed optimizer updates before the current step. The first update uses `t = 0`. Set `--relative-power` to choose another starting value. Omitting `--relative-tau` keeps the exponent fixed. The schedule needs no stopping horizon, and resuming or extending a run continues from the saved step. The logged `power` is the exponent used for the last update of each interval.

In Python, construct `RelativePolyak(model.parameters(), power=0.5, tau=20000)` and call `opt.step(loss, completed_steps=t)`. Use a device scalar for `t` during CUDA graph replay. The schedule adds no per-weight state.

To train with the SinkGD direction, run the following command. The default output directory for this configuration is `runs/sinkgd-5`.

```powershell
.\.venv\Scripts\python.exe train.py --sinkgd-iters 5
```

Use `--alpha`, `--max-lr` or `--loss-floor` to change the step size calculation, and `--out` to choose a separate run directory. For a quick CPU check, run

```powershell
.\.venv\Scripts\python.exe train.py --device cpu --precision fp32 --layers 2 --heads 2 --width 32 --context 32 --batch 4 --steps 10 --eval-batches 2 --out runs/smoke
```

## Resume and evaluation

Repeat the original command with `--resume`. The step count is the total target. The trainer saves `latest.pt` atomically at evaluation and save intervals. It checks the optimizer settings and restores the model, sampler and RNG states. Only load trusted checkpoints. Use the same configuration and data when resuming. Target steps and logging or saving intervals can change.

Each run writes `metrics.json` with cross-entropy, perplexity, accuracy and weight norm on fixed validation windows. Training diagnostics cover the interval since the last log, evaluation or checkpoint. Save stdout to retain every interval.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
