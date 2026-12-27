import json
import math
import os
import subprocess
from pathlib import Path

import pytest
import torch

from benchmarks import synthetic_matrix_bench as bench


def test_all_benchmark_presets_run_with_matching_initial_conditions(capsys):
    names = ["adamw", "muon", *bench.COMET_VARIANTS]
    bench.main(
        [
            "--device",
            "cpu",
            "--width",
            "4",
            "--hidden",
            "16",
            "--samples",
            "8",
            "--steps",
            "3",
            "--optimizers",
            ",".join(names),
        ]
    )
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    runs = rows[: len(names)]
    assert [row["optimizer"] for row in runs] == names
    assert len({row["initial_loss"] for row in runs}) == 1
    assert all(math.isfinite(row["final_loss"]) for row in runs)
    assert sum(row["wins"] for row in rows[len(names) : -1]) == 1
    assert rows[-1]["best_mean_final_loss"] == min(runs, key=lambda r: r["final_loss"])["optimizer"]


@pytest.mark.parametrize("name", ["aurora", "aurora_vr", "comet", "comet_eq_column_decay"])
def test_benchmark_reports_actual_settings(name):
    args = bench.parse_args(["--pp-beta", "0.75", "--pp-blend-final", "0.1", "--steps", "3"])
    opt, settings = bench.make_optimizer(name, [torch.nn.Parameter(torch.ones(8, 4))], args)
    assert settings["pp_beta"] == 0.75
    assert settings["pp_blend_steps"] == 3
    assert all(opt.param_groups[0][key] == value for key, value in settings.items())


def test_nanochat_launcher_explains_missing_checkout(tmp_path):
    launcher = Path(__file__).parents[1] / "benchmarks/nanochat_1080ti_core_smoke.sh"
    result = subprocess.run(
        ["bash", str(launcher)],
        env={**os.environ, "NANOCHAT_DIR": str(tmp_path)},
        text=True,
        capture_output=True,
    )
    assert result.returncode == 1
    assert "NANOCHAT_DIR" in result.stderr
    assert "runs/comet_1080ti_core_smoke.sh" in result.stderr
