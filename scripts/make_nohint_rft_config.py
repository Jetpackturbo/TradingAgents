"""RFT config for from-scratch OCD (no seed, no mutation hints, no planted-feature scenario).

``mode: ocd`` with empty ``seed_expr`` / ``mutation_hints`` and a generic scenario
(horizon + symbol only). Default reward is train-OLS calibrated return R²
(``synth_eval.return_pred``); pass ``--reward direction`` for the older ladder.

    python scripts/make_nohint_rft_config.py \\
        --world-dir runs/worlds/uwtc_resting_vwap \\
        --run-dir runs/hyak/uwtc_resting_vwap_nohint_local \\
        --model-path /gscratch/socialrl/jackpli/models/Qwen3-1.7B --n-gpus 4 \\
        --project-name trading_agents_vwap_r2_nohint --reward return_pred
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def task_bank(train_dir: Path, scenario: str, symbol: str) -> dict:
    idx = pd.read_parquet(sorted((train_dir / "data").glob("*_1m.parquet"))[0]).index
    days = pd.date_range(
        pd.Timestamp(idx[0]).normalize() + pd.Timedelta(days=1),
        pd.Timestamp(idx[-1]).normalize(),
        freq="D",
    )
    tasks = []
    for i, d in enumerate(days):
        s, e = str(d.date()), str((d + pd.Timedelta(days=1)).date())
        tasks.append({
            "id": f"no_seed__day_{i + 1}",
            "seed_id": "",
            "seed_name": "",
            # Empty family/seed_name so prompts.py does not emit Seed/Task family labels.
            "family": "",
            "seed_expr": "",
            "time_split": f"day_{i + 1}",
            "start_date": s,
            "end_date": e,
            "bar_minutes": 5,
            "scenario": scenario,
            "mutation_hints": [],
            "symbol": symbol,
        })
    return {"metadata": {"num_tasks": len(tasks), "symbol": symbol, "mode": "ocd_nohint"}, "tasks": tasks}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--world-dir", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--n-gpus", type=int, default=4)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--train-batch-size", type=int, default=32)
    ap.add_argument("--rollout-n", type=int, default=8)
    ap.add_argument("--train-gold-seeds", type=int, default=8)
    ap.add_argument("--reward-workers", type=int, default=16)
    ap.add_argument("--ray-cpus", type=int, default=None)
    ap.add_argument("--lr", default="1e-6")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--symbol", default=None)
    ap.add_argument("--project-name", default="trading_agents_nohint")
    ap.add_argument("--reward", choices=["return_pred", "direction"], default="return_pred",
                    help="return_pred = train-OLS R² (1−SSE/SST); direction = sign accuracy")
    ap.add_argument(
        "--reward-impl",
        choices=["ground_truth", "marginal_r2"],
        default="ground_truth",
        help="ground_truth = baseline proxy=train R²; marginal_r2 = diversity variant "
             "(blend of standalone train R² and incremental multi-factor archive R²)",
    )
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--entropy-coeff", type=float, default=0.0,
                    help="Passed as actor_rollout_ref.actor.entropy_coeff override (0 = baseline)")
    ap.add_argument("--marginal-alpha", type=float, default=0.7,
                    help="Weight on marginal R² in blended reward (only for --reward-impl marginal_r2)")
    ap.add_argument("--archive-max-size", type=int, default=8)
    args = ap.parse_args()

    world = Path(args.world_dir).resolve()
    run = Path(args.run_dir).resolve()
    run.mkdir(parents=True, exist_ok=True)
    golds = sorted((world / "gold").glob("seed_*"))[: args.train_gold_seeds]
    if not golds:
        raise SystemExit(f"no gold seeds under {world / 'gold'}")

    data_files = sorted((world / "train" / "data").glob("*_1m.parquet"))
    if not data_files:
        raise SystemExit(f"no *_1m.parquet under {world / 'train' / 'data'}")
    symbol = args.symbol or data_files[0].name[: -len("_1m.parquet")]
    # Generic only: horizon + symbol. No planted feature, decoy, oracle, or seed wording.
    if args.reward == "return_pred":
        scenario = (
            f"single-asset prediction of the next 30-minute return "
            f"(percent price change) on synthetic symbol {symbol}"
        )
        reward_kind = "return_pred"
        reward_evaluator = "synth_eval.return_pred:build_return_pred_evaluator"
    else:
        scenario = (
            f"single-asset direction of the next 30-minute return on synthetic symbol {symbol}"
        )
        reward_kind = "direction"
        reward_evaluator = "synth_eval.single_asset:build_direction_evaluator"

    bank_path = run / "task_bank.yaml"
    bank_path.write_text(yaml.safe_dump(task_bank(world / "train", scenario, symbol), sort_keys=False))

    overrides = [f"data.seed={args.seed}"]
    if args.ray_cpus:
        overrides.append(f"ray_init.num_cpus={args.ray_cpus}")
    if args.entropy_coeff and float(args.entropy_coeff) != 0.0:
        overrides.append(f"actor_rollout_ref.actor.entropy_coeff={float(args.entropy_coeff)}")
    reward_kwargs = {
        "train_dir": str(world / "train"),
        "gold_dirs": [str(g) for g in golds],
        "symbol": symbol,
        "bar_minutes": 5,
        "horizon_bars": 6,
        "warmup_days": 1.0,
        "n_boot": 200,
    }
    if args.reward_impl == "marginal_r2":
        reward_kwargs.update({
            "alpha": float(args.marginal_alpha),
            "archive_max_size": int(args.archive_max_size),
            "admit_min_r2": 0.05,
            "admit_max_corr": 0.92,
        })
    rft = {
        "backend": "pure_verl",
        "mode": "ocd",
        "reward_kind": reward_kind,
        "single_asset_symbol": symbol,
        "bar_minutes": 5,
        "horizon_bars": 6,
        "data_dir": str(world / "train" / "data"),
        "reward_impl": args.reward_impl,
        "reward_evaluator": reward_evaluator,
        "reward_kwargs": reward_kwargs,
        "reward_workers": args.reward_workers if args.reward_impl == "ground_truth" else 1,
        "experiment_name": run.name,
        "project_name": args.project_name,
        "output_dir": str(run / "generated_factors"),
        "run_root": str(run),
        "task_bank_path": str(bank_path),
        "task_sampler_seed": args.seed,
        "model_path": args.model_path,
        "n_gpus": args.n_gpus,
        "total_epochs": 1,
        "train_batch_size": args.train_batch_size,
        "rollout_n": args.rollout_n,
        "train_prompt_rows": args.train_batch_size * args.steps,
        "val_prompt_rows": args.train_batch_size,
        "val_n": 1,
        "save_freq": -1,
        "test_freq": -1,
        "max_prompt_length": 3000,
        "max_response_length": 256,
        "max_model_len": 4096,
        "gpu_memory_utilization": 0.6,
        "temperature": float(args.temperature),
        "lr": args.lr,
        "relative_reward": False,
        "diversity_reward": False,
        "residual_response_reward": False,
        "xsec_behavior_diversity": False,
        "extra_overrides": overrides,
    }
    cfg_path = run / "rft_config.yaml"
    cfg_path.write_text(yaml.safe_dump({"rft": rft}, sort_keys=False))
    # Distinct archived copy so hinted run configs stay untouched.
    archive = run / "rft_config_nohint.yaml"
    archive.write_text(cfg_path.read_text())
    print(cfg_path)


if __name__ == "__main__":
    main()
