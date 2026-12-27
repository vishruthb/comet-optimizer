# Comet experiments

Run the commands below from the repository root. The synthetic script runs
on a CPU with PyTorch installed. The nanochat launcher needs a separate
training checkout.

## Compare optimizers on the same data

```sh
python benchmarks/synthetic_matrix_bench.py \
    --device cpu --optimizers adamw,muon,comet,aurora \
    --steps 100 --seeds 1337,1338,1339
```

A two-layer network learns the outputs of a fixed random teacher.
Each seed initializes identical student weights across optimizers.
`--data-seed` controls the teacher and training examples separately.
The default problem uses 256 examples, width 128, and hidden width 512.

The benchmark uses learning rates of 0.2 for Muon and Comet and 0.01 for
AdamW. The standalone Comet optimizer defaults to 0.02. Use `--muon-lr`,
`--comet-lr`, and `--adamw-lr` to change the comparison.

For a scheduled blend, run the same seeds with the schedule enabled.

```sh
python benchmarks/synthetic_matrix_bench.py \
    --device cpu --optimizers muon,comet \
    --steps 100 --seeds 1337,1338,1339 \
    --pp-blend 0.55 --pp-blend-final 0.10
```

The schedule spans the run unless you specify `--pp-blend-steps`.
Each line of output is JSON. Per-run rows include the problem dimensions,
seed, settings, losses, and timing. Aggregate rows summarize final loss
and wins across seeds. `final_loss` is the training MSE on the last forward
pass before the last update. Only CUDA runs measure peak device memory.

Use these runs to check behavior on the fixed regression problem. Evaluate
language-model quality separately with held-out text.

## Available updates

Pass a mode to `Comet(params, update_mode="...")`. Each mode also has a
benchmark preset of the same name. The benchmark keeps its original
standalone Muon control for consistency with historical runs.

| Family | Modes | What varies |
| --- | --- | --- |
| Comet | `comet`, `comet_rect`, `comet2` | Tall-only balancing, balancing both rectangular orientations, or full preconditioning before projection |
| Muon | `muon`, `muon2`, `muon2f` | Baseline, full second moment, or factored second moment before projection |
| Aurora | `aurora`, `aurora_vr` | Simple-quintic projection with optional factored variance reduction |
| Adaptive updates | `namo`, `namo_d`, `trasmuon`, `vamuon_vs`, `vamuon_nsr` | Norm adaptation, energy damping, or variance scaling |
| Alternative geometry | `mano`, `mud` | Tangent-space updates or triangular decorrelation |

The benchmark also includes AdamW and eight Comet presets. These presets
combine existing options and are only names for `--optimizers`.

| Preset | Change from Comet |
| --- | --- |
| `comet_eq_row`, `comet_eq_column`, `comet_eq_row_column` | Balance RMS before projection with strength 0.5 |
| `comet_eq_column_decay` | Decay column balancing from 0.5 to zero |
| `comet_tangent` | Remove the radial component of each gradient row |
| `comet_plus` | Combine row balancing before projection, tangent projection, and RMS clipping |
| `comet_adago`, `comet_adago_full` | Adapt the learning rate by gradient norm, optionally setting the blend to 1 |

## Run the external nanochat benchmark

The [launcher](nanochat_1080ti_core_smoke.sh) looks for
`runs/comet_1080ti_core_smoke.sh` in a patched nanochat checkout. The
default location is `../nanochat`. The training script, patches, and
original logs are absent from this repository.

```sh
NANOCHAT_DIR=/path/to/patched/nanochat bash benchmarks/nanochat_1080ti_core_smoke.sh
```

For a new comparison, record the training commit, hardware, seeds, schedule,
validation BPB, full CORE score, elapsed time, model FLOP utilization, and
peak memory. Compare quality at equal wall-clock budgets as well as equal
step counts.
