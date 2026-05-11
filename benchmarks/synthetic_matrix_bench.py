"""Deterministic synthetic matrix benchmark for Comet.

This is intentionally small and dependency-light. It optimizes a two-layer MLP
on a fixed random regression task and compares AdamW, a Muon-style matrix
baseline, and Comet.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import sys
import time

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from comet_optimizer import Comet, muon_update, new_second_momentum_buffer


COMET_VARIANTS = {
    "comet": {},
    "comet_rect": {"update_mode": "comet_rect"},
    "aurora": {"update_mode": "aurora", "pp_beta": 0.5, "pp_blend": 1.0},
    "aurora_vr": {"update_mode": "aurora_vr", "pp_beta": 0.5, "pp_blend": 1.0},
    "mano": {"update_mode": "mano"},
    "namo": {"update_mode": "namo"},
    "namo_d": {"update_mode": "namo_d"},
    "trasmuon": {"update_mode": "trasmuon"},
    "comet_eq_row": {"equilibration_mode": "row", "equilibration_strength": 0.5},
    "comet_eq_column": {"equilibration_mode": "column", "equilibration_strength": 0.5},
    "comet_eq_column_decay": {
        "equilibration_mode": "column",
        "equilibration_strength": 0.5,
        "equilibration_strength_final": 0.0,
    },
    "comet_eq_row_column": {"equilibration_mode": "row_column", "equilibration_strength": 0.5},
    "comet_tangent": {"row_tangent": True},
    "comet_plus": {
        "equilibration_mode": "row",
        "equilibration_strength": 0.5,
        "row_tangent": True,
        "trust_clip": 2.0,
        "trust_beta": 0.9,
    },
    "comet_adago": {"adago": True},
    "comet_adago_full": {"adago": True, "pp_blend": 1.0},
    "muon2f": {"update_mode": "muon2f"},
    "muon2": {"update_mode": "muon2"},
    "mud": {"update_mode": "mud"},
    "comet2": {"update_mode": "comet2"},
    "vamuon_vs": {"update_mode": "vamuon_vs"},
    "vamuon_nsr": {"update_mode": "vamuon_nsr"},
}


class TinyMLP(torch.nn.Module):
    def __init__(self, width: int, hidden: int):
        super().__init__()
        self.up = torch.nn.Linear(width, hidden, bias=False)
        self.down = torch.nn.Linear(hidden, width, bias=False)

    def forward(self, x):
        return self.down(torch.relu(self.up(x)).square())


def make_data(samples: int, width: int, device: torch.device, seed: int):
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    x = torch.randn(samples, width, generator=gen, device=device)
    teacher = TinyMLP(width, 4 * width).to(device)
    with torch.no_grad():
        for p in teacher.parameters():
            p.normal_(generator=gen)
        y = teacher(x)
    return x, y


class MatrixMuon(torch.optim.Optimizer):
    """Small standalone Muon baseline for the synthetic matrix benchmark."""

    def __init__(
        self,
        params,
        lr: float = 0.2,
        momentum: float = 0.95,
        beta2: float = 0.9,
        weight_decay: float = 0.0,
        ns_steps: int = 5,
        cautious_weight_decay: bool = True,
    ):
        defaults = dict(
            lr=lr,
            momentum=momentum,
            beta2=beta2,
            weight_decay=weight_decay,
            ns_steps=ns_steps,
            cautious_weight_decay=cautious_weight_decay,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            wd = group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.ndim != 2:
                    raise ValueError(f"MatrixMuon only handles 2D parameters, got {tuple(p.shape)}")
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(p)
                if "second_momentum_buffer" not in state:
                    state["second_momentum_buffer"] = new_second_momentum_buffer(p)
                update = muon_update(
                    p.grad,
                    state["momentum_buffer"],
                    state["second_momentum_buffer"],
                    momentum=group["momentum"],
                    beta2=group["beta2"],
                    ns_steps=group["ns_steps"],
                )
                update = update * max(1.0, p.size(-2) / p.size(-1)) ** 0.5
                if wd:
                    if group["cautious_weight_decay"]:
                        mask = (update * p) >= 0
                        p.sub_(lr * update + lr * wd * p * mask)
                    else:
                        p.mul_(1 - lr * wd)
                        p.add_(update, alpha=-lr)
                else:
                    p.add_(update, alpha=-lr)
        return loss


def run_one(name: str, args, device: torch.device, seed: int):
    torch.manual_seed(seed)
    model = TinyMLP(args.width, args.hidden).to(device)
    x, y = make_data(args.samples, args.width, device, args.data_seed)
    if name == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=args.adamw_lr, betas=(0.8, 0.95), weight_decay=args.weight_decay)
        hparams = {"lr": args.adamw_lr}
    elif name == "muon":
        opt = MatrixMuon(model.parameters(), lr=args.muon_lr, momentum=0.95, beta2=args.beta2, weight_decay=args.weight_decay)
        hparams = {"lr": args.muon_lr, "beta2": args.beta2}
    elif name in COMET_VARIANTS:
        pp_blend_final = None if args.pp_blend_final < 0 else args.pp_blend_final
        pp_blend_steps = None if pp_blend_final is None else (args.pp_blend_steps if args.pp_blend_steps > 0 else args.steps)
        variant = COMET_VARIANTS[name]
        opt = Comet(
            model.parameters(),
            lr=args.comet_lr,
            momentum=0.95,
            beta2=args.beta2,
            weight_decay=args.weight_decay,
            pp_iterations=args.pp_iterations,
            pp_beta=args.pp_beta,
            pp_blend=variant.get("pp_blend", args.pp_blend),
            pp_blend_final=pp_blend_final,
            pp_blend_steps=pp_blend_steps,
            equilibration_mode=variant.get("equilibration_mode", "none"),
            equilibration_strength=variant.get("equilibration_strength", 1.0),
            equilibration_strength_final=variant.get("equilibration_strength_final"),
            equilibration_strength_steps=args.steps if "equilibration_strength_final" in variant else None,
            row_tangent=variant.get("row_tangent", False),
            trust_clip=variant.get("trust_clip"),
            trust_beta=variant.get("trust_beta", 0.99),
            adago=variant.get("adago", False),
            adago_gamma=None if args.adago_gamma < 0 else args.adago_gamma,
            adago_eps=args.adago_eps,
            adago_v0=args.adago_v0,
            update_mode=variant.get("update_mode", "comet"),
            muon2f_beta2=args.muon2f_beta2,
            muon2f_eps=args.muon2f_eps,
            muon2f_ns_steps=args.muon2f_ns_steps,
            muon2_beta2=args.muon2_beta2,
            muon2_eps=args.muon2_eps,
            muon2_ns_steps=args.muon2_ns_steps,
            mud_passes=args.mud_passes,
            mud_eps=args.mud_eps,
            vamuon_gamma=args.vamuon_gamma,
            vamuon_eps=args.vamuon_eps,
        )
        hparams = {
            "lr": args.comet_lr,
            "beta2": args.beta2,
            "pp_iterations": args.pp_iterations,
            "pp_beta": args.pp_beta,
            "pp_blend": variant.get("pp_blend", args.pp_blend),
            "pp_blend_final": pp_blend_final,
            "pp_blend_steps": pp_blend_steps,
            **variant,
            "adago_gamma": None if args.adago_gamma < 0 else args.adago_gamma,
            "adago_eps": args.adago_eps,
            "adago_v0": args.adago_v0,
            "equilibration_strength_steps": args.steps if "equilibration_strength_final" in variant else None,
            "muon2f_beta2": args.muon2f_beta2,
            "muon2f_eps": args.muon2f_eps,
            "muon2f_ns_steps": args.muon2f_ns_steps,
            "muon2_beta2": args.muon2_beta2,
            "muon2_eps": args.muon2_eps,
            "muon2_ns_steps": args.muon2_ns_steps,
            "mud_passes": args.mud_passes,
            "mud_eps": args.mud_eps,
            "vamuon_gamma": args.vamuon_gamma,
            "vamuon_eps": args.vamuon_eps,
        }
    else:
        raise ValueError(name)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    start = time.time()
    losses = []
    for step in range(args.steps):
        pred = model(x)
        loss = torch.nn.functional.mse_loss(pred, y)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(float(loss.detach().cpu()))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.time() - start
    return {
        "optimizer": name,
        "seed": seed,
        "hparams": hparams,
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "min_loss": min(losses),
        "seconds": elapsed,
        "ms_per_step": 1000 * elapsed / args.steps,
        "peak_memory_mib": (torch.cuda.max_memory_allocated(device) / 1024 / 1024) if device.type == "cuda" else 0,
    }


def parse_seeds(seed_arg: str, default_seed: int) -> list[int]:
    if not seed_arg:
        return [default_seed]
    return [int(seed.strip()) for seed in seed_arg.split(",") if seed.strip()]


def summarize_results(rows: list[dict]) -> list[dict]:
    by_name: dict[str, list[dict]] = {}
    by_seed: dict[int, list[dict]] = {}
    for row in rows:
        by_name.setdefault(row["optimizer"], []).append(row)
        by_seed.setdefault(row["seed"], []).append(row)

    wins = {name: 0 for name in by_name}
    for seed_rows in by_seed.values():
        best = min(seed_rows, key=lambda row: row["final_loss"])
        wins[best["optimizer"]] += 1

    summaries = []
    for name, opt_rows in sorted(by_name.items()):
        finals = [row["final_loss"] for row in opt_rows]
        times = [row["ms_per_step"] for row in opt_rows]
        summaries.append(
            {
                "type": "aggregate",
                "optimizer": name,
                "seeds": len(opt_rows),
                "mean_final_loss": statistics.fmean(finals),
                "std_final_loss": statistics.stdev(finals) if len(finals) > 1 else 0.0,
                "mean_ms_per_step": statistics.fmean(times),
                "wins": wins[name],
            }
        )
    return summaries


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--optimizers", default="adamw,muon,comet")
    parser.add_argument("--adamw-lr", type=float, default=1e-2)
    parser.add_argument("--muon-lr", type=float, default=0.2)
    parser.add_argument("--comet-lr", type=float, default=0.2)
    parser.add_argument("--beta2", type=float, default=0.9)
    parser.add_argument("--pp-iterations", type=int, default=2)
    parser.add_argument("--pp-beta", type=float, default=0.6)
    parser.add_argument("--pp-blend", type=float, default=0.10)
    parser.add_argument("--pp-blend-final", type=float, default=-1.0, help="final Comet blend for a linear schedule (-1 = constant)")
    parser.add_argument("--pp-blend-steps", type=int, default=-1, help="schedule length in optimizer steps (default: --steps)")
    parser.add_argument("--adago-gamma", type=float, default=-1.0, help="AdaGO norm clamp gamma for adago variants (-1 = unclamped)")
    parser.add_argument("--adago-eps", type=float, default=0.0, help="AdaGO absolute minimum step size for adago variants")
    parser.add_argument("--adago-v0", type=float, default=0.0, help="AdaGO initial accumulator square root for adago variants")
    parser.add_argument("--muon2f-beta2", type=float, default=0.95)
    parser.add_argument("--muon2f-eps", type=float, default=1e-8)
    parser.add_argument("--muon2f-ns-steps", type=int, default=3)
    parser.add_argument("--muon2-beta2", type=float, default=0.95)
    parser.add_argument("--muon2-eps", type=float, default=1e-8)
    parser.add_argument("--muon2-ns-steps", type=int, default=3)
    parser.add_argument("--mud-passes", type=int, default=1)
    parser.add_argument("--mud-eps", type=float, default=1e-6)
    parser.add_argument("--vamuon-gamma", type=float, default=1.0)
    parser.add_argument("--vamuon-eps", type=float, default=1e-8)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--data-seed", type=int, default=1234)
    parser.add_argument("--seeds", default="", help="comma-separated seeds; overrides --seed when set")
    args = parser.parse_args()

    device = torch.device(args.device)
    names = [name.strip() for name in args.optimizers.split(",") if name.strip()]
    valid = {"adamw", "muon", *COMET_VARIANTS}
    unknown = sorted(set(names) - valid)
    if unknown:
        raise ValueError(f"Unknown optimizers: {unknown}; valid={sorted(valid)}")

    seeds = parse_seeds(args.seeds, args.seed)
    results = [run_one(name, args, device, seed) for seed in seeds for name in names]
    for row in results:
        print(json.dumps(row, sort_keys=True))
    for row in summarize_results(results):
        print(json.dumps(row, sort_keys=True))
    print(json.dumps({"best_mean_final_loss": min(summarize_results(results), key=lambda r: r["mean_final_loss"])["optimizer"]}, sort_keys=True))


if __name__ == "__main__":
    main()
