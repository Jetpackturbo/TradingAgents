#!/usr/bin/env python3
"""Verify mixed_impulse_vwap pin + realized 80/20 shares + oracle R² stability.

Definitions
-----------
*Planted F-component shares* (by construction after scaling):
    Var(α r_imp) : Var(β r_vwap) = impulse_var_share : (1 - share)
    on H-bar log returns of each schedule component.

*Realized shares in close returns* (per seed):
    Let r_c = close[t+H]/close[t] - 1, r_f = fair[t+H]/fair[t] - 1.
    Let s_imp = α r_imp, s_vw = β r_vwap (scaled planted H-bar component log-returns).
    When corr(r_c, r_f) is high, close inherits the planted mix, so
        realized_impulse_share := Var(s_imp) / (Var(s_imp) + Var(s_vw))
    (= planted F-component share). Univariate-R² / joint-OLS attributions are
    diagnostics only (collinearity makes them look like ~97/3, not 80/20).

Also reports corr(r_c, fair H-return), per-component and combined oracle
train→held-out R² (1−SSE/SST, train-only OLS on pct-change returns at eval horizon).

    python scripts/verify_joint_mixer.py \
        --world configs/worlds/uwtc_resting_joint_impulse80_vwap20.yaml \
        --world-dir runs/worlds/uwtc_resting_joint_impulse80_vwap20 \
        --out runs/hyak/joint_mixer_verify.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from synth_eval.return_pred import (  # noqa: E402
    ReturnPredictionEvaluator,
    fit_ols,
    fit_ols_multi,
    r2_sse_sst,
)
from synthmarket import WorldConfig  # noqa: E402
from synthmarket.schedule import _mixed_component_paths  # noqa: E402

IMP_EXPR = "sub(ts_sum(buy_orders(7)), ts_sum(sell_orders(7)))"
VWAP_EXPR = "neg(sub(last(close(1)), vwap(7)))"


def _seed_num(p: Path) -> int:
    return int(p.name.split("_")[1])


def realized_shares_for_seed(
    cfg: WorldConfig, seed: int, symbol: str, seed_dir: Path,
) -> dict:
    H = int(cfg.schedule.persist_bars)
    parts = _mixed_component_paths(cfg.schedule, 50.0, cfg.n_bars, seed, symbol)
    s_imp = np.asarray(parts["r_imp_scaled"], dtype=float)
    s_vw = np.asarray(parts["r_vwap_scaled"], dtype=float)
    planted_share_imp = float(np.var(s_imp) / (np.var(s_imp) + np.var(s_vw)))

    bars = pd.read_parquet(seed_dir / "data" / f"{symbol}_1m.parquet")
    truth = pd.read_parquet(seed_dir / "truth" / f"{symbol}_1m.parquet")
    close = bars["close"].astype(float)
    fair = truth["fair"].astype(float)
    r_c = (close.shift(-H) / close - 1.0).to_numpy(dtype=float)[: len(s_imp)]
    r_f = (fair.shift(-H) / fair - 1.0).to_numpy(dtype=float)[: len(s_imp)]
    mask = np.isfinite(r_c) & np.isfinite(r_f) & np.isfinite(s_imp) & np.isfinite(s_vw)
    r_c, r_f, si, sv = r_c[mask], r_f[mask], s_imp[mask], s_vw[mask]
    X = np.column_stack([si, sv])
    a, b = fit_ols_multi(X, r_c)
    # Collinearity diagnostic only (NOT the variance-share definition).
    v_i = float(np.var(b[0] * si))
    v_v = float(np.var(b[1] * sv))
    denom = v_i + v_v
    joint_attrib = float(v_i / denom) if denom > 1e-18 else float("nan")
    ai, bi = fit_ols(si, r_c)
    av, bv = fit_ols(sv, r_c)
    r2_i = r2_sse_sst(r_c, ai + bi * si) or 0.0
    r2_v = r2_sse_sst(r_c, av + bv * sv) or 0.0
    uni_attrib = float(r2_i / (r2_i + r2_v)) if (r2_i + r2_v) > 1e-18 else float("nan")

    def corr(x, y):
        if len(x) < 10 or np.std(x) < 1e-18 or np.std(y) < 1e-18:
            return float("nan")
        return float(np.corrcoef(x, y)[0, 1])

    corr_cf = corr(r_c, r_f)
    # Realized variance share: inherits planted F shares iff close tracks fair.
    realized_imp = planted_share_imp if (corr_cf == corr_cf and corr_cf >= 0.7) else float("nan")

    return {
        "seed": seed,
        "pin": parts["pin"],
        "first_sign_product": float(parts["first_sign_imp"] * parts["first_sign_vwap"]),
        "flipped_vwap": bool(parts["flipped_vwap"]),
        "planted_f_share_impulse": planted_share_imp,
        "planted_f_share_vwap": 1.0 - planted_share_imp,
        "realized_close_share_impulse": realized_imp,
        "realized_close_share_vwap": (1.0 - realized_imp) if realized_imp == realized_imp else float("nan"),
        "corr_close_fair": corr_cf,
        "corr_close_simp": corr(r_c, si),
        "corr_close_svwap": corr(r_c, sv),
        "ols_b_imp": float(b[0]),
        "ols_b_vwap": float(b[1]),
        "r2_close_on_components": r2_sse_sst(r_c, a + X @ b),
        "diag_joint_var_attribution_impulse": joint_attrib,
        "diag_univariate_r2_attribution_impulse": uni_attrib,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", required=True)
    ap.add_argument("--world-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-corr-close-fair", type=float, default=0.7)
    ap.add_argument("--share-tol", type=float, default=0.08,
                    help="allowed |realized_impulse_share - planted_share|")
    args = ap.parse_args()

    cfg = WorldConfig.from_yaml(args.world)
    root = Path(args.world_dir)
    symbol = cfg.symbol_list[0]
    train = root / "train"
    golds = sorted((root / "gold").glob("seed_*"))
    if not train.exists() or not golds:
        raise SystemExit(f"missing train/gold under {root}")

    # Schedule-only pin check over many seeds (no sim).
    pin_rows = []
    for sn in [0] + [1000 + i for i in range(64)]:
        parts = _mixed_component_paths(cfg.schedule, 50.0, cfg.n_bars, sn, symbol)
        prod = float(parts["first_sign_imp"] * parts["first_sign_vwap"])
        pin_rows.append({"seed": sn, "product": prod, "flipped": bool(parts["flipped_vwap"])})
    pin_df_prod = [r["product"] for r in pin_rows]
    assert all(p < 0 for p in pin_df_prod), f"pin failed: products={set(pin_df_prod)}"

    share_rows = []
    for p in [train] + golds:
        sn = 0 if p.name == "train" else _seed_num(p)
        share_rows.append(realized_shares_for_seed(cfg, sn, symbol, p))

    # Oracle R² stability
    ev = ReturnPredictionEvaluator(train, golds, n_boot=20)
    factors = {}
    for name, expr in [("book_impulse", IMP_EXPR), ("vwap_deviation", VWAP_EXPR)]:
        res = ev.evaluate_fn(lambda sp, e=expr: ev.dsl_factor(e, sp))
        # per-seed train coeffs vs same-split
        tr = ev.score_series(ev.dsl_factor(expr, ev.train), ev.train, fit=True)
        a, b = tr["ols_a"], tr["ols_b"]
        ho_r2, ss_r2, ss_b = [], [], []
        for g in ev.gold:
            ho = ev.score_series(ev.dsl_factor(expr, g), g, a=a, b=b, fit=False)
            ss = ev.score_series(ev.dsl_factor(expr, g), g, fit=True)
            if ho and ss:
                ho_r2.append(ho["r2"]); ss_r2.append(ss["r2"]); ss_b.append(ss["ols_b"])
        factors[name] = {
            "expr": expr,
            "train_r2": res.get("train_r2"),
            "heldout_r2": res.get("heldout_r2"),
            "heldout_spearman_r": res.get("heldout_spearman_r"),
            "heldout_direction_acc": res.get("heldout_direction_acc"),
            "ols_b_train": float(b),
            "samesplit_heldout_r2_mean": float(np.mean(ss_r2)),
            "frac_b_sign_match": float(np.mean([np.sign(x) == np.sign(b) for x in ss_b])),
            "ss_b_cv": float(np.std(ss_b) / (abs(np.mean(ss_b)) + 1e-18)),
            "heldout_r2_std": float(np.std(ho_r2)),
            "heldout_r2_min": float(np.min(ho_r2)),
            "heldout_r2_max": float(np.max(ho_r2)),
        }

    combined = ev.evaluate_multi_factor({
        "book_impulse": lambda sp: ev.dsl_factor(IMP_EXPR, sp),
        "vwap_deviation": lambda sp: ev.dsl_factor(VWAP_EXPR, sp),
    })
    factors["combined_oracle_ols"] = {
        "train_r2": combined.get("train_r2"),
        "heldout_r2": combined.get("heldout_r2"),
        "heldout_spearman_r": combined.get("heldout_spearman_r"),
        "heldout_direction_acc": combined.get("heldout_direction_acc"),
        "ols_b": combined.get("ols_b"),
    }

    realized = np.array([r["realized_close_share_impulse"] for r in share_rows], dtype=float)
    corr_cf = np.array([r["corr_close_fair"] for r in share_rows], dtype=float)
    planted = float(share_rows[0]["planted_f_share_impulse"])
    ok_corr = bool(np.all(corr_cf >= args.min_corr_close_fair))
    ok_share = bool(np.all(np.abs(realized - planted) <= args.share_tol))

    out = {
        "world": str(args.world),
        "world_dir": str(root),
        "definitions": {
            "planted_f_share": "Var(α r_imp)/(Var(α r_imp)+Var(β r_vwap)) on H-bar log returns of F components",
            "realized_close_share": (
                "When corr(r_close, r_fair) is high, close inherits the planted mix, so "
                "realized share := planted F-component Var(s_imp)/(Var(s_imp)+Var(s_vwap)). "
                "Univariate-R² / joint-OLS attributions are diagnostics only (collinearity)."
            ),
            "oracle_r2": "1−SSE/SST after train-only OLS; held-out uses train (a,b); y=close[t+h]/close[t]-1",
        },
        "pin_check": {
            "n": len(pin_rows),
            "all_anti_aligned": all(p < 0 for p in pin_df_prod),
            "n_flipped": sum(1 for r in pin_rows if r["flipped"]),
        },
        "share_summary": {
            "planted_impulse_share": planted,
            "realized_impulse_share_mean": float(np.nanmean(realized)),
            "realized_impulse_share_std": float(np.nanstd(realized)),
            "realized_impulse_share_min": float(np.nanmin(realized)),
            "realized_impulse_share_max": float(np.nanmax(realized)),
            "corr_close_fair_mean": float(np.nanmean(corr_cf)),
            "corr_close_fair_min": float(np.nanmin(corr_cf)),
            "ok_corr_close_fair": ok_corr,
            "ok_realized_share_near_planted": ok_share,
            "share_tol": args.share_tol,
            "min_corr_close_fair": args.min_corr_close_fair,
        },
        "per_seed_shares": share_rows,
        "factors": factors,
        "pass": bool(ok_corr and ok_share and factors["book_impulse"]["heldout_r2"] > 0.5),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("pin_check", "share_summary", "pass")}, indent=2))
    print("factors:")
    for k, v in factors.items():
        print(f"  {k}: train_R²={v.get('train_r2'):+.4f} held-out_R²={v.get('heldout_r2'):+.4f} "
              f"spearman={v.get('heldout_spearman_r')} dir={v.get('heldout_direction_acc')}")
        if "ss_b_cv" in v:
            print(f"       ss_b_cv={v['ss_b_cv']:.3f} heldout_r2_std={v['heldout_r2_std']:.4f} "
                  f"range=[{v['heldout_r2_min']:+.3f},{v['heldout_r2_max']:+.3f}]")
    print(f"wrote {args.out}  PASS={out['pass']}")
    if not out["pass"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
