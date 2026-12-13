# Fractional Activation Polyak

Two equally sized weight changes can move a layer's output by very different amounts. The current minibatch shows which input features are large. This optimizer uses those measurements to scale gradient columns, then takes one global Polyak step. It keeps no gradient history between updates.

Read the [paper](output/pdf/fractional-relative-polyak.pdf) for the derivation, a worked example, limitations and plots. The [LaTeX source](output/pdf/fractional-relative-polyak.tex) contains the figures and references.

## From a loss target to an update

1. Let `L` be mean batch cross-entropy and `g` its gradient over all distinct parameters. Ask for a step `s` with `dot(g, s) = -alpha * L`. This is a target under a first-order approximation with a zero reference loss. The true loss can rise.
2. At a linear layer, freeze the inputs `X` and consider `delta_Y = X @ delta_W.T`. Flatten batch and sequence dimensions into rows. The squared output change averaged over rows depends on `X.T @ X / len(X)`.
3. Drop the cross terms and soften each diagonal cost with a power. A column driven by larger activations costs more to change. The exponent is a design choice. `rho=0` gives ordinary Polyak and `rho=2` gives the damped diagonal output-change cost.
4. Minimize the weighted sum of squared changes subject to the loss target. The direction divides each gradient by its cost. The global multiplier enforces the target.

```text
q[j]    = mean(X[:, j] ** 2)
cost[j] = (q[j] + 0.001) ** (rho / 2)
D[:, j] = G[:, j] / cost[j]
S       = sum((G * D).sum() for all parameter tensors)
eta     = alpha * L / S
W       = W - eta * D
```

The winning TinyStories settings were **alpha = 0.25 and rho = 0.4**. This divides by the fifth root of the damped mean square. They are the current defaults. A new dataset, batch size or model may need different values.

Biases, LayerNorm parameters and standalone embeddings use `D = G`. The tied embedding and output projection use the combined gradient once and use projection inputs for scaling. A zero dot product skips the update. Tiny positive values can produce large steps.

```python
from torch.nn import functional as F
from polyak import ActivationPolyak

optimizer = ActivationPolyak(model, alpha=0.25, rho=0.4)
optimizer.zero_grad()  # Clear old input statistics before the forward pass.
loss = F.cross_entropy(model(inputs).flatten(0, 1), targets.flatten())
loss.backward()
optimizer.step(loss)
# Call optimizer.close() when finished to detach the hooks.
```

Use dense FP32 parameters and gradients on one device. The hooks pool statistics across calls to linear layers within one step. For equal-size microbatches, average the losses and the gradients over the same microbatches.

**Gradient-buffer reuse.** `step(loss)` first computes the global denominator by summing squared gradients down each column and dividing by the column cost. It then writes `eta * D` into each existing `.grad` buffer and subtracts it from the parameter. This saves a separate FP32 direction tensor for every weight. Inspect raw gradients before `step()` and call `zero_grad()` before the next training forward pass. Finish all microbatches before stepping.

The measurements below predate buffer reuse. The new reduction order can change FP32 rounding, so training trajectories can differ even with the same seed.

## TinyStories results on three fresh seeds

We froze both optimizers after the seed 22 sweep and tested seeds 23, 24 and 25. Within each pair the two runs shared the initial weights and training-window sequence. AdamW ran first for seeds 23 and 25. Fractional activation Polyak (alpha 0.25, rho 0.4) ran first for seed 24. All six final checkpoints were rescored on the same full validation split.

| Seed | AdamW at 480 s | Polyak at 480 s | AdamW at 38,237 steps | Polyak at 38,237 steps |
|---|---:|---:|---:|---:|
| 23 | 1.65393 | **1.64248** | 1.69660 | **1.68832** |
| 24 | **1.61063** | 1.63873 | **1.64931** | 1.68567 |
| 25 | **1.63428** | 1.64815 | **1.67878** | 1.68549 |
| Mean loss | **1.63294** | 1.64312 | **1.67490** | 1.68649 |
| Sample standard deviation | 0.02168 | 0.00474 | 0.02388 | 0.00158 |

AdamW won two pairs at both budgets. At eight minutes the mean paired loss difference (Polyak minus AdamW) was +0.01017 nats/token with a sample standard deviation of 0.02003. AdamW averaged 59.11% accuracy and 489.1M tokens versus 58.76% and 449.5M tokens for Polyak. Polyak used zero optimizer history and showed less variation in this small sample. Three seeds on the same validation split leave substantial uncertainty about the ranking.

The [paired results](results/paired-seeds.csv) include both budgets for all runs. To reproduce, prepare the cache as described below and run `python paired.py --seeds 23 24 25 --rescore` in the project environment. Rerunning resumes saved trials. Use `--report-only --rescore` to verify completed checkpoints without training.

## Original TinyStories sweep on seed 22

One RTX 5090, seed 22, 480 training seconds per run. Lower cross-entropy is better. Accuracy is top-1 token accuracy. All scores in this table use the 4,885,612 next-token targets in the full validation stream.

| Optimizer | Updates | Loss at 480 s | Loss at 38,237 updates | Accuracy at 480 s | History |
|---|---:|---:|---:|---:|---:|
| Plain SGD | 60,548 | 1.78003 | 1.87934 | 56.63% | 0 MiB |
| AdamW | 59,960 | 1.63732 | 1.68787 | **59.11%** | 67.07 MiB |
| Fractional activation Polyak | 54,532 | **1.63595** | **1.68322** | 58.90% | 0 MiB |

The selected run is Pareto optimal **among the measured settings for validation loss and persistent optimizer tensor bytes**. It stored as little history as SGD and had the lowest observed loss. AdamW trained faster and led on accuracy. The implementation used in this sweep allocated a temporary FP32 direction (33.54 MiB) and current input statistics (53.75 KiB). Peak GPU memory was not measured in the sweep.

All four settings with `alpha=0.25` ranked first through fourth by endpoint loss. We selected the winner on the same split used to report the scores. The 0.00137 loss gap to AdamW is small, with one seed and 20 settings against a single configuration per baseline. Independent seeds, equal tuning budgets and a held-out test are needed to establish an advantage.

- [Ranked grid](results/sweep.csv) includes all 20 settings, step and token counts, perplexity, accuracy and equal-token losses.
- [Full validation scores](results/comparison.csv) include the 313,237,504-token comparison and eight-minute endpoints.
- [Validation curves](results/curves.csv) use fixed random windows of 262,144 targets in total. The paper plots the minute checkpoints and omits the initial and equal-step samples.
- [Feature scales](results/input_scales.csv) measure the selected model in FP32 on the first 32 validation windows. The cost ratios use the 90th and 10th percentiles of damped input RMS per layer.

## Reproduce the experiment

On Windows with Python 3.12 and a suitable NVIDIA driver, run these commands from the repository root. The recorded runs used PyTorch 2.11.0+cu128.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe prepare.py --revision f54c09fd23315a6f9c86f9dc80f725de7d8f9c64
```

The [TinyStories dataset](https://huggingface.co/datasets/roneneldan/TinyStories) is cached as separate uint16 training and validation streams. The byte-level BPE vocabulary has 4,096 tokens. Story boundaries use EOS. Compare the cache to the [experiment manifest](results/manifest.json) and reuse the same files for all runs.

```powershell
.\.venv\Scripts\python.exe benchmark.py --out runs/comparison
.\.venv\Scripts\python.exe sweep.py --out runs/grid --reuse runs/comparison/activation-fractional
.\.venv\Scripts\python.exe report.py --sweep runs/grid --baselines runs/comparison --out runs/report --rescore
```

The benchmark runs AdamW (rate 0.001, betas 0.9 and 0.95, decay 0.01), SGD (rate 0.1, no momentum or decay) and the fractional optimizer. The sweep uses five alpha values from 0.10 to 0.30 and four rho values from 0.2 to 0.5. Omit `--reuse` to run the entire grid independently. In the reported sweep the reused pair was (0.30, 0.5). The (0.10, 0.2) run resumed at six minutes after a restart.

Training includes sampling, warmup, CUDA graph capture and replay. Evaluation and checkpoint writes are outside the clock. Throughput depends on hardware and cache state. Each minute the scripts save `latest.pt` and `metrics.json`. Rerun the sweep in the same directory after interruption. It checks completed settings and resumes partial checkpoints. Use `--resume` for the benchmark. The report checks configurations and sampler states and can re-evaluate all 22 final models on CUDA.

## Step-based training and tests

```powershell
.\.venv\Scripts\python.exe train.py --alpha 0.25 --rho 0.4 --steps 50000 --out runs/train
.\.venv\Scripts\python.exe train.py --alpha 0.25 --rho 0.4 --steps 60000 --out runs/train --resume
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The step target is cumulative. The default model has six 320-wide blocks, five heads and a 256-token context. Each update uses 32 windows. For a small CPU check after preparing data, use

```powershell
.\.venv\Scripts\python.exe train.py --device cpu --precision fp32 --layers 2 --heads 2 --width 32 --context 32 --batch 4 --steps 10 --eval-batches 2 --out runs/smoke
```

## Paper

Compile the source twice with pdfLaTeX. The local draft lists RamG and GPT Astra. The [arXiv source archive](output/pdf/arxiv-source.zip) defines `\arxivversion` to list RamG as author and disclose GPT Astra's contributions in the text, following [arXiv's guidance](https://github.com/arXiv/arxiv-docs/blob/develop/source/help/prep.md).
