"""Post-eval for R² (train-OLS calibrated) nohint GRPO runs.

Scores every late/early expression with ReturnPredictionEvaluator and reports
held-out R² (1−SSE/SST), Spearman r, and direction_acc. Also writes dominant-alpha
stats including top-6 families by peak step share.

    python scripts/return_pred_posteval.py \\
        --rollout-dir .../rollout_log --world-dir runs/worlds/uwtc_resting_vwap \\
        --precheck precheck.json --out posteval --oracle-key vwap_deviation
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from synth_eval.dominant_alpha import (  # noqa: E402
    classify_alpha,
    top_families_by_peak_share,
    write_dominant_alpha_report,
)
from synth_eval.return_pred import ReturnPredictionEvaluator  # noqa: E402

_EV: ReturnPredictionEvaluator | None = None


def _score(expr: str) -> dict | None:
    return _EV(expr)


def load_rollouts(rollout_dir: Path) -> dict[int, list[dict]]:
    steps = {}
    for f in sorted(rollout_dir.glob("*.jsonl"), key=lambda p: int(p.stem)):
        rows = [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
        steps[int(f.stem)] = rows
    return steps


def weighted(rows: list[dict], scores: dict, key: str) -> np.ndarray:
    vals = []
    for r in rows:
        e = r.get("expr")
        if not e or scores.get(e) is None:
            continue
        v = scores[e].get(key)
        if v is not None and np.isfinite(v):
            vals.append(float(v))
    return np.asarray(vals, dtype=float)


def boot_ci(x: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    if len(x) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main() -> None:
    global _EV
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollout-dir", required=True)
    ap.add_argument("--world-dir", required=True)
    ap.add_argument("--precheck", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--run-dir", default=None, help="for dominant_alpha.json (default: parent of out)")
    ap.add_argument("--window", type=int, default=5)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--oracle-key", default=None,
                    help="precheck.factors key for planted oracle (optional gate)")
    ap.add_argument("--min-heldout-r2", type=float, default=None,
                    help="absolute late held-out R² bar; default = 0.5 × oracle if available else 0.3")
    ap.add_argument("--planted-family-substr", default=None,
                    help="substring that marks planted family win (e.g. vwap, book imbalance, momentum)")
    args = ap.parse_args()

    steps = load_rollouts(Path(args.rollout_dir))
    if not steps:
        raise SystemExit(f"no rollout dumps under {args.rollout_dir}")
    order = sorted(steps)
    early_steps, late_steps = order[: args.window], order[-args.window:]
    early = [r for s in early_steps for r in steps[s]]
    late = [r for s in late_steps for r in steps[s]]

    pre = json.loads(Path(args.precheck).read_text())
    # return_pred_precheck nests under worlds[]; single-world prechecks put factors at top.
    if "factors" not in pre and "worlds" in pre:
        # pick matching world
        wname = Path(args.world_dir).name
        match = next((w for w in pre["worlds"] if w.get("world") == wname), None)
        if match:
            pre = {**pre, **match}

    root = Path(args.world_dir)
    _EV = ReturnPredictionEvaluator(
        root / "train", sorted((root / "gold").glob("seed_*")),
        symbol=pre.get("symbol"), n_boot=50,
    )
    exprs = sorted({r["expr"] for r in early + late if r.get("expr")})
    ctx = mp.get_context("fork") if "fork" in mp.get_all_start_methods() else None
    if ctx is not None and args.workers > 1 and exprs:
        with ProcessPoolExecutor(args.workers, mp_context=ctx) as pool:
            scores = dict(zip(exprs, pool.map(_score, exprs, chunksize=4)))
    else:
        scores = {e: _score(e) for e in exprs}

    def pack(name: str, rows: list[dict], ids: list[int]) -> dict:
        r2 = weighted(rows, scores, "heldout_r2")
        if len(r2) == 0:
            r2 = weighted(rows, scores, "gold")  # alias
        spr = weighted(rows, scores, "heldout_spearman_r")
        dacc = weighted(rows, scores, "heldout_direction_acc")
        top = Counter(
            r["expr"] for r in rows if r.get("expr") and scores.get(r["expr"]) is not None
        ).most_common(5)

        def metric_bundle(e: str) -> dict:
            s = scores[e] or {}
            return {
                "expr": e,
                "count": dict(top)[e],
                "heldout_r2": s.get("heldout_r2", s.get("gold")),
                "train_r2": s.get("train_r2", s.get("proxy")),
                "heldout_spearman_r": s.get("heldout_spearman_r"),
                "heldout_direction_acc": s.get("heldout_direction_acc"),
                "family": classify_alpha(e),
            }

        return {
            "steps": ids,
            "rollouts": len(rows),
            "valid_frac": float(np.mean([float(r.get("valid", 0)) for r in rows])) if rows else 0.0,
            "heldout_r2_mean": float(r2.mean()) if len(r2) else float("nan"),
            "heldout_r2_ci95": boot_ci(r2),
            "heldout_spearman_r_mean": float(spr.mean()) if len(spr) else float("nan"),
            "heldout_direction_acc_mean": float(dacc.mean()) if len(dacc) else float("nan"),
            # Keep gold_mean alias = held-out R² for plot scripts that still read it.
            "gold_mean": float(r2.mean()) if len(r2) else float("nan"),
            "gold_ci95": boot_ci(r2),
            "distinct_valid_exprs": len({r["expr"] for r in rows if r.get("expr") and scores.get(r["expr"])}),
            "top_exprs": [metric_bundle(e) for e, _ in top],
            "dominant_family": classify_alpha(top[0][0]) if top else None,
        }

    summary = {
        "early": pack("early", early, early_steps),
        "late": pack("late", late, late_steps),
    }
    L = summary["late"]

    oracle_r2 = float("nan")
    oracle_key = args.oracle_key
    factors = pre.get("factors") or {}
    if oracle_key and oracle_key in factors:
        oracle_r2 = float(factors[oracle_key].get("heldout_r2", factors[oracle_key].get("gold", float("nan"))))
    min_r2 = args.min_heldout_r2
    if min_r2 is None:
        min_r2 = 0.5 * oracle_r2 if np.isfinite(oracle_r2) else 0.3

    planted_sub = (args.planted_family_substr or "").lower()
    dom = str(L.get("dominant_family") or "").lower()
    planted_won = bool(planted_sub and planted_sub in dom)

    checks = [
        {"check": f"late held-out R² (1−SSE/SST, train-fit) >= {min_r2:.3f}",
         "measured": f"{L['heldout_r2_mean']:+.4f}",
         "pass": bool(np.isfinite(L["heldout_r2_mean"]) and L["heldout_r2_mean"] >= min_r2)},
        {"check": "late valid-expression rate >= 0.8",
         "measured": f"{L['valid_frac']:.3f}",
         "pass": bool(L["valid_frac"] >= 0.8)},
        {"check": f"late dominant family matches planted ({planted_sub or 'n/a'})",
         "measured": str(L.get("dominant_family")),
         "pass": planted_won if planted_sub else True,
         "fatal": False},
    ]
    fatal = [c for c in checks if c.get("fatal", True)]
    verdict = "PASS" if all(c["pass"] for c in fatal) else "FAIL"

    run_dir = Path(args.run_dir) if args.run_dir else Path(args.out).resolve().parent
    dom_path = write_dominant_alpha_report(run_dir)
    top6 = top_families_by_peak_share(run_dir, k=6)

    out = {
        "verdict": verdict,
        "kind": "return_pred",
        "metric": "R² = 1 − SSE/SST after train-only OLS ŷ=a+b·factor; held-out uses train (a,b)",
        "returns": "y = close[t+h]/close[t] − 1",
        "world_dir": str(root),
        "symbol": _EV.symbol,
        "oracle_key": oracle_key,
        "oracle_heldout_r2": oracle_r2,
        "min_heldout_r2": min_r2,
        "planted_won": planted_won,
        "summary": summary,
        "top6_families_by_peak_step_share": top6,
        "checks": checks,
        "n_gold": len(_EV.gold),
    }
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "posteval.json").write_text(json.dumps(out, indent=2))

    lines = [
        f"# Return-prediction posteval: {verdict}",
        "",
        f"World `{root}`; symbol `{_EV.symbol}`; {len(_EV.gold)} held-out seeds.",
        "R² = 1 − SSE/SST after train-only OLS calibration; returns = percent price change.",
        f"Oracle key `{oracle_key}` held-out R² {oracle_r2:+.4f}; pass bar held-out R² >= {min_r2:.3f}.",
        "",
        "| window | held-out R² | Spearman r | direction_acc | valid | dominant family |",
        "|---|---|---|---|---|---|",
    ]
    for name in ("early", "late"):
        S = summary[name]
        lines.append(
            f"| {name} | {S['heldout_r2_mean']:+.4f} | {S['heldout_spearman_r_mean']:+.4f} | "
            f"{S['heldout_direction_acc_mean']:+.4f} | {S['valid_frac']:.3f} | {S.get('dominant_family')} |"
        )
    lines += ["", "## Top expressions (late)", ""]
    for t in L["top_exprs"]:
        lines.append(
            f"- `{t['expr']}` x{t['count']}: held-out R² {t['heldout_r2']:+.4f}, "
            f"Spearman r {t.get('heldout_spearman_r')}, dir_acc {t.get('heldout_direction_acc')} "
            f"[{t['family']}]"
        )
    lines += ["", "## Top-6 families by peak step share", ""]
    for i, f in enumerate(top6, 1):
        lines.append(
            f"{i}. {f['family']} — peak share {f['peak_share']:.3f} @ step {f['peak_step']} "
            f"(steps as mode: {f['n_steps_as_mode']})"
        )
    lines += ["", "## Checks", ""]
    for c in checks:
        lines.append(f"- [{'PASS' if c['pass'] else 'FAIL'}] {c['check']}: {c['measured']}")
    (out_dir / "report.md").write_text("\n".join(lines) + "\n")
    print(f"return_pred_posteval {verdict}: {out_dir / 'report.md'}")
    print(f"dominant alpha: {L.get('dominant_family')} -> {dom_path}")
    sys.exit(0 if verdict == "PASS" else 1)


if __name__ == "__main__":
    main()
