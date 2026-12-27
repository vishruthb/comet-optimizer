# Comet

<p align="center">
  <img src="cat.jpg" alt="A kitten with a maple leaf on its head" width="500">
</p>

Comet is a PyTorch optimizer for **2D hidden weights**. It started as a
nanochat experiment exploring how much of Aurora's row balancing can be
combined with Muon's faster matrix updates.

On tall matrices, Comet mixes a row-balanced direction into the Muon update.
Square and wide matrices use the same projection as the included Muon baseline.

## Install

From the repository root, use Python 3.10 or newer.

```sh
python -m pip install -e .
```

## Train a hidden layer

Give Comet the hidden weight matrices. Use a separate optimizer for embeddings,
output heads, biases, and normalization parameters. Each parameter should belong
to one optimizer.

```python
import torch
from comet_optimizer import Comet

hidden = torch.nn.Linear(32, 128)
head = torch.nn.Linear(128, 8)
matrices = Comet([hidden.weight], lr=0.02)
other = torch.optim.AdamW([hidden.bias, *head.parameters()], lr=1e-3)

x = torch.randn(16, 32)
target = torch.randn(16, 8)
matrices.zero_grad(set_to_none=True)
other.zero_grad(set_to_none=True)
loss = torch.nn.functional.mse_loss(head(hidden(x).relu()), target)
loss.backward()
matrices.step()
other.step()
```

## How the update works

1. Combine gradients with momentum, then approximate the polar factor with
   five Polar Express iterations.
2. For a tall matrix, compute a second direction with two rounds of row
   balancing. The target squared norm per row is the column count divided by
   the row count. `pp_beta` controls how strongly row scales adjust between rounds.
3. Blend the directions and normalize with a factored second moment. The
   optimizer scales the update by the matrix aspect ratio before applying it.

| Setting | Default | Effect |
| --- | ---: | --- |
| `pp_blend` | 0.10 | Fraction of the balanced direction. Zero skips row balancing. |
| `pp_iterations` | 2 | Number of balanced projections on a tall matrix. |
| `pp_beta` | 0.60 | Exponent for the row-scale correction. |
| `momentum` | 0.95 | Decay for the gradient moving average. |
| `beta2` | 0.90 | Decay for the factored second moment. |

The default blend costs three polar projections per tall matrix. Lowering
the blend from 0.55 to 0.10 changes the direction but keeps that cost.
To decay it linearly, set `pp_blend=0.55`, `pp_blend_final=0.10`, and
`pp_blend_steps` to the desired schedule length in optimizer steps.

See the [experiment guide](benchmarks/README.md) for the 15 update modes,
the synthetic benchmark, and the external nanochat setup.

## Historical nanochat results

These results came from a 200-step d12 run on a GTX 1080 Ti. Lower validation
bits per byte (BPB) is better. Scheduled Comet used the 0.55 to 0.10 blend.

| Optimizer | Validation bpb | Time | Peak memory |
|---|---:|---:|---:|
| Aurora, 2 projection iterations | 2.130442 | 3.41m | 4944.41 MiB |
| Aurora, 1 projection iteration | 2.131034 | 2.27m | 4944.41 MiB |
| Scheduled Comet | 2.131265 | 1.62m | 5134.68 MiB |
| Tuned Muon | 2.131409 | 1.25m | 5080.40 MiB |

Scheduled Comet improved on tuned Muon by 0.000144 BPB and took about 30%
longer. Aurora achieved the lowest BPB. The original logs and seed variation
are unavailable here, so this small difference does not establish an advantage.
Full CORE evaluation and model FLOP utilization remain unreported.

## Development

```sh
python -m pip install -e '.[dev]'
python -m pytest -q
ruff check .
ruff format --check .
```

Start with [the core update](comet_optimizer/core.py) and
[the PyTorch wrapper](comet_optimizer/comet.py). The shared
[projection routines](comet_optimizer/projections.py), optional
[transforms](comet_optimizer/transforms.py), and
[experimental variants](comet_optimizer/variants.py) live in separate modules.

[MIT license](LICENSE)
