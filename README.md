# Fractional Relative Polyak

Train a TinyStories language model with fixed `alpha = 0.20`, `p = 0.5` and `eps = 1e-6`. The optimizer stores no per-parameter history.

## Update

For each minibatch, let `L` be the mean cross-entropy and `g` its gradient. The direction scales each gradient by the fourth root of the squared weight plus epsilon. One global multiplier sets the size of the update.

```
d = (w**2 + 1e-6)**0.25 * g
eta = 0.20 * L / dot(g, d)
w -= eta * d
```

The dot product covers all parameters with gradients, including biases and LayerNorm scales. Tied weights count once. Epsilon lets zero weights move. A zero dot product skips the update.

When the dot product is positive, the linear approximation predicts a 20% decrease in the minibatch loss. The actual loss can increase.

```python
import torch
from polyak import RelativePolyak

optimizer = RelativePolyak(model.parameters())
optimizer.zero_grad(set_to_none=True)
loss = torch.nn.functional.cross_entropy(model(inputs).flatten(0, 1), targets.flatten())
loss.backward()
optimizer.step(loss)
```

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

Start a 50,000-step run with the defaults. Checkpoints and metrics go to `runs/relative-polyak`.

```powershell
.\.venv\Scripts\python.exe train.py
```

To match the seed and update count of the 10-minute experiment, use the command below. Elapsed time depends on the hardware and training loop.

```powershell
.\.venv\Scripts\python.exe train.py --steps 37972 --seed 22 --out runs/relative-37972
```

For a quick CPU check, run

```powershell
.\.venv\Scripts\python.exe train.py --device cpu --precision fp32 --layers 2 --heads 2 --width 32 --context 32 --batch 4 --steps 10 --eval-batches 2 --out runs/smoke
```

## Resume and evaluation

Repeat the original command with `--resume`. The step count is the total target. The trainer saves `latest.pt` atomically at evaluation and save intervals. It checks the optimizer settings and restores the model, sampler and RNG states. Only load trusted checkpoints. Use the same configuration and data when resuming. Target steps and logging or saving intervals can change.

Each run writes `metrics.json` with cross-entropy, perplexity, accuracy and weight norm on fixed validation windows. Training diagnostics cover the interval since the last log, evaluation or checkpoint. Save stdout to retain every interval.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
