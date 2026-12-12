"""CPU precheck: OLS-calibrated R² ceilings on the single-stock ladder worlds.

For each world, score the planted oracle, always-long, fixed lag-7 return, multi-lag
price-only OLS, and (on VWAP) the hint-free surrogate under train-fit → train/held-out
R² (1−SSE/SST), Spearman r, and direction_acc.

    python scripts/return_pred_precheck.py \
        --worlds-root runs/worlds \
        --out runs/hyak/return_pred_precheck.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from synth_eval.return_pred import (  # noqa: E402
    DEFAULT_PRICE_LAGS,
    ReturnPredictionEvaluator,
)

LONG_EXPR = "last(close(1))"
LAG7_EXPR = "sub(last(close(7)), first(close(7)))"
# Hint-free VWAP run 43906337 late mode (price-zscore spread, not VWAP).
VWAP_SURROGATE = (
    "sub(neg(zscore(last(close(120)), close(120))), zscore(last(close(240)), close(240)))"
)
BOOK_IMPULSE_EXPR = "sub(ts_sum(buy_orders(7)), ts_sum(sell_orders(7)))"
VWAP_ORACLE_EXPR = "neg(sub(last(close(1)), vwap(7)))"

WORLDS = [
    {
        "name": "uwtc_resting_up",
        "oracle_name": "always_long",
        "oracle_expr": LONG_EXPR,
        "extra": {},
    },
    {
        "name": "uwtc_resting_mom",
        "oracle_name": "momentum",
        "oracle_expr": LAG7_EXPR,
        "extra": {},
    },
    {
        "name": "uwtc_resting_vwap",
        "oracle_name": "vwap_deviation",
        "oracle_expr": VWAP_ORACLE_EXPR,
        "extra": {"vwap_surrogate_nohint": VWAP_SURROGATE},
    },
    {
        "name": "uwtc_resting_vwap_noisy_r2",
        "oracle_name": "vwap_deviation",
        "oracle_expr": VWAP_ORACLE_EXPR,
        "extra": {"vwap_surrogate_nohint": VWAP_SURROGATE},
    },
    {
        "name": "uwtc_resting_book_impulse",
        "oracle_name": "book_impulse",
        "oracle_expr": BOOK_IMPULSE_EXPR,
        "extra": {},
    },
    {
        "name": "uwtc_resting_book_ramp",
        "oracle_name": "book_ramp",
        "oracle_expr": "sub(last(buy_orders(1)), last(sell_orders(1)))",
        "extra": {},
    },
    {
        "name": "uwtc_resting_joint_impulse80_vwap20",
        "oracle_name": "book_impulse",
        "oracle_expr": BOOK_IMPULSE_EXPR,
        "extra": {"vwap_deviation": VWAP_ORACLE_EXPR},
        "combined": {
            "book_impulse": BOOK_IMPULSE_EXPR,
            "vwap_deviation": VWAP_ORACLE_EXPR,
        },
    },
]


def _slim(res: dict) -> dict:
    keys = (
        "valid", "proxy", "gold", "se", "gold_se",
        "train_r2", "heldout_r2",
        "train_spearman_r", "heldout_spearman_r",
        "train_direction_acc", "heldout_direction_acc",
        "ols_a", "ols_b", "proxy_n_samples", "gold_n_seeds",
        "factor_std", "y_std", "coverage",
        "kind", "lags", "factor_names",
    )
    return {k: res.get(k) for k in keys if k in res}


def _print_factor(name: str, res: dict) -> None:
    tr = res.get("train_r2", float("nan"))
    ho = res.get("heldout_r2", float("nan"))
    sr = res.get("heldout_spearman_r", float("nan"))
    da = res.get("heldout_direction_acc", float("nan"))
    print(
        f"  {name:28s}  train_R²={tr:+.4f}  held-out_R²={ho:+.4f}  "
        f"held-out_Spearman_r={sr:+.4f}  held-out_dir_acc={da:+.4f}"
    )


def score_world(root: Path) -> tuple:
    golds = sorted((root / "gold").glob("seed_*"))
    if not (root / "train").exists() or not golds:
        return None
    ev = ReturnPredictionEvaluator(root / "train", golds, n_boot=50)
    return ev, golds


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds-root", default="runs/worlds")
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", nargs="*", default=None, help="optional world name filter")
    ap.add_argument(
        "--price-lags",
        type=int,
        nargs="*",
        default=list(DEFAULT_PRICE_LAGS),
        help="lookbacks (bars) for multi-lag price-only OLS baseline",
    )
    args = ap.parse_args()
    root = Path(args.worlds_root)
    lags = tuple(args.price_lags)
    rows = []
    for spec in WORLDS:
        if args.only and spec["name"] not in args.only:
            continue
        wdir = root / spec["name"]
        print(f"\n== {spec['name']} ==")
        if not wdir.exists():
            print(f"  SKIP missing {wdir}")
            rows.append({"world": spec["name"], "error": f"missing {wdir}"})
            continue
        try:
            loaded = score_world(wdir)
        except Exception as exc:
            print(f"  ERROR loading: {exc}")
            rows.append({"world": spec["name"], "error": str(exc)})
            continue
        if loaded is None:
            rows.append({"world": spec["name"], "error": "missing train/gold"})
            continue
        ev, golds = loaded

        def fac(expr: str):
            return lambda sp: ev.dsl_factor(expr, sp)

        exprs = {
            spec["oracle_name"]: spec["oracle_expr"],
            "always_long": LONG_EXPR,
            "lag7_return": LAG7_EXPR,
            **spec.get("extra", {}),
        }
        factors = {}
        for name, expr in exprs.items():
            res = ev.evaluate_fn(fac(expr))
            factors[name] = {"expr": expr, **_slim(res)}
            _print_factor(name, res)

        # Fixed multi-lag price-only OLS baseline (train coeffs → held-out).
        ml = ev.evaluate_multilag_price(lags=lags)
        factors["multilag_price_ols"] = {
            "expr": f"OLS(past_ret lags={list(lags)})",
            **_slim(ml),
        }
        _print_factor("multilag_price_ols", ml)

        combined = None
        if spec.get("combined"):
            fns = {n: fac(e) for n, e in spec["combined"].items()}
            combined = ev.evaluate_multi_factor(fns)
            factors["combined_oracle_ols"] = {
                "expr": "+".join(spec["combined"].keys()),
                **_slim(combined),
            }
            _print_factor("combined_oracle_ols", combined)

        rows.append({
            "world": spec["name"],
            "world_dir": str(wdir),
            "symbol": ev.symbol,
            "n_gold": len(golds),
            "horizon_bars": ev.horizon_bars,
            "bar_minutes": ev.bar_minutes,
            "oracle_name": spec["oracle_name"],
            "price_lags": list(lags),
            "factors": factors,
        })

    out = {
        "metric": "R² = 1 − SSE/SST after train-only OLS ŷ=a+b·factor; held-out uses train (a,b)",
        "returns": "y = close[t+h]/close[t] − 1",
        "price_only_baselines": {
            "lag7_return": LAG7_EXPR,
            "multilag_price_ols": list(lags),
        },
        "worlds": rows,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
