#!/usr/bin/env python3
"""Calibrate schedule.idio_sigma so the planted oracle's train→held-out R² hits a target.

Uses small gold-seed worlds (CPU). Writes the chosen idio_sigma into the world YAML and
a JSON calibration log.

    python scripts/calibrate_oracle_r2.py \
        --world configs/worlds/uwtc_resting_vwap_noisy_r2.yaml \
        --oracle-expr 'neg(sub(last(close(1)), vwap(7)))' \
        --target-r2 0.25 --tol 0.03 \
        --out runs/calibration/vwap_noisy_r2.json
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from synth_eval.return_pred import ReturnPredictionEvaluator  # noqa: E402
from synthmarket import WorldConfig, simulate_world  # noqa: E402


def _score_oracle(
    world_yaml: dict,
    oracle_expr: str,
    gold_seeds: int,
    workers: int | None,
    *,
    days: int | None = None,
) -> dict:
    data = dict(world_yaml)
    if days is not None:
        data = {**data, "days": int(days)}
    cfg = WorldConfig.model_validate(data)
    with tempfile.TemporaryDirectory(prefix="cal_r2_") as td:
        root = Path(td)
        train = root / "train"
        summary = simulate_world(cfg, 0, train, workers=workers)
        if not summary.get("invariants_ok", False):
            raise RuntimeError("train invariants failed")
        golds = []
        for i in range(gold_seeds):
            g = root / "gold" / f"seed_{1000 + i}"
            s = simulate_world(cfg, 1000 + i, g, workers=workers)
            if not s.get("invariants_ok", False):
                raise RuntimeError(f"gold seed {1000 + i} invariants failed")
            golds.append(g)
        ev = ReturnPredictionEvaluator(train, golds, n_boot=20)
        res = ev.evaluate_fn(lambda sp: ev.dsl_factor(oracle_expr, sp))
        return {
            "idio_sigma": float(cfg.schedule.idio_sigma),
            "train_r2": res.get("train_r2"),
            "heldout_r2": res.get("heldout_r2"),
            "heldout_spearman_r": res.get("heldout_spearman_r"),
            "heldout_direction_acc": res.get("heldout_direction_acc"),
            "valid": bool(res.get("valid")),
            "n_gold": len(golds),
        }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", required=True)
    ap.add_argument("--oracle-expr", required=True)
    ap.add_argument("--target-r2", type=float, default=0.25)
    ap.add_argument("--tol", type=float, default=0.03)
    ap.add_argument("--gold-seeds", type=int, default=4)
    ap.add_argument("--lo", type=float, default=1e-5)
    ap.add_argument("--hi", type=float, default=5e-3)
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--cal-days", type=int, default=2,
                    help="shorten world days during calibration (full days used at gen time)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--write-yaml", action="store_true",
                    help="overwrite schedule.idio_sigma in --world")
    args = ap.parse_args()

    world_path = Path(args.world)
    raw = yaml.safe_load(world_path.read_text()) or {}
    rows = []

    # Anchor: idio=0 (clean ceiling) and endpoints.
    for sig in (0.0, args.lo, args.hi):
        raw["schedule"]["idio_sigma"] = float(sig)
        t0 = time.time()
        row = _score_oracle(
            raw, args.oracle_expr, args.gold_seeds, args.workers, days=args.cal_days,
        )
        row["elapsed_s"] = time.time() - t0
        rows.append(row)
        print(f"idio_sigma={sig:.6g}  held-out_R²={row['heldout_r2']:+.4f}  "
              f"dir_acc={row['heldout_direction_acc']:+.4f}  ({row['elapsed_s']:.0f}s)")

    clean_r2 = rows[0]["heldout_r2"]
    lo, hi = float(args.lo), float(args.hi)
    best = min(rows[1:], key=lambda r: abs((r["heldout_r2"] or 99) - args.target_r2))

    for it in range(args.iters):
        mid = 0.5 * (lo + hi)
        raw["schedule"]["idio_sigma"] = float(mid)
        t0 = time.time()
        row = _score_oracle(
            raw, args.oracle_expr, args.gold_seeds, args.workers, days=args.cal_days,
        )
        row["elapsed_s"] = time.time() - t0
        rows.append(row)
        r2 = row["heldout_r2"]
        print(f"[iter {it}] idio_sigma={mid:.6g}  held-out_R²={r2:+.4f}  ({row['elapsed_s']:.0f}s)")
        if r2 is None or not row["valid"]:
            hi = mid
            continue
        if abs(r2 - args.target_r2) < abs((best["heldout_r2"] or 99) - args.target_r2):
            best = row
        # Higher idio → lower oracle R².
        if r2 > args.target_r2:
            lo = mid
        else:
            hi = mid
        if abs(r2 - args.target_r2) <= args.tol:
            break

    chosen = float(best["idio_sigma"])
    raw["schedule"]["idio_sigma"] = chosen
    out = {
        "world": str(world_path),
        "oracle_expr": args.oracle_expr,
        "target_r2": args.target_r2,
        "tol": args.tol,
        "clean_heldout_r2": clean_r2,
        "chosen_idio_sigma": chosen,
        "chosen_heldout_r2": best.get("heldout_r2"),
        "chosen_heldout_spearman_r": best.get("heldout_spearman_r"),
        "chosen_heldout_direction_acc": best.get("heldout_direction_acc"),
        "metric": "R² = 1 − SSE/SST after train-only OLS; held-out uses train (a,b)",
        "returns": "y = close[t+h]/close[t] − 1",
        "rows": rows,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"\nchose idio_sigma={chosen:.6g}  held-out_R²={best.get('heldout_r2'):+.4f}  "
          f"(target {args.target_r2})")
    print(f"wrote {args.out}")
    if args.write_yaml:
        world_path.write_text(yaml.safe_dump(raw, sort_keys=False))
        print(f"updated {world_path}")


if __name__ == "__main__":
    main()
