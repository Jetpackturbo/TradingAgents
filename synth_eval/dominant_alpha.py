"""Track the dominant learned expression / alpha family across GRPO rollout steps."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any


def windows(expr: str) -> list[int]:
    return sorted({int(x) for x in re.findall(
        r"(?:close|open|high|low|volume|vwap|buy_orders|sell_orders)\((\d+)\)", expr or "")})


def classify_alpha(expr: str) -> str:
    """Coarse economic label for a QuantEvolver DSL expression."""
    if not expr:
        return "invalid/empty"
    e = expr.replace(" ", "")
    if "vwap(" in e:
        if "neg(sub(" in e and "vwap(" in e:
            return f"vwap deviation mean-reversion (wins {windows(e)})"
        if "sub(" in e and "vwap(" in e:
            return f"close−vwap deviation (wins {windows(e)})"
        return f"vwap-based (wins {windows(e)})"
    if "buy_orders" in e or "sell_orders" in e:
        if "sub(" in e and "buy_orders" in e and "sell_orders" in e:
            return f"book imbalance buy−sell (wins {windows(e)})"
        if "buy_orders" in e and "sell_orders" not in e:
            return f"buy-order flow (wins {windows(e)})"
        if "sell_orders" in e:
            return f"sell-order flow (wins {windows(e)})"
        return f"book order-flow (wins {windows(e)})"
    if (("div(last(close(" in e) or ("sub(last(close(" in e)) and "first(close(" in e:
        return f"momentum/return (wins {windows(e)})"
    if "zscore(last(close(" in e:
        if "neg(neg(" in e:
            return f"sum of price-zscores (wins {windows(e)})"
        if e.startswith("sub(neg(zscore") and ",neg(zscore" in e:
            return f"long−short price-zscore spread (wins {windows(e)})"
        m = re.findall(r"zscore\(last\(close\((\d+)\)", e)
        if len(m) >= 2:
            a, b = int(m[0]), int(m[1])
            if a > b:
                return f"long−short price-zscore spread (wins {sorted([a, b])})"
            return f"short−long price-zscore spread (wins {sorted([a, b])})"
        return f"price-zscore (wins {windows(e)})"
    if e in ("last(close(1))",) or re.fullmatch(r"last\(close\(\d+\)\)", e):
        return "always-long (price level)"
    if e.startswith("neg(last(close"):
        return "always-short (neg price)"
    return f"other ({e[:48]})"


def load_steps(run_dir: str | Path) -> dict[int, list[dict]]:
    run = Path(run_dir)
    dirs = sorted(run.glob("pure_verl/experiments/*/rollout_log"))
    if not dirs:
        return {}
    steps: dict[int, list[dict]] = {}
    for f in dirs[0].glob("*.jsonl"):
        steps[int(f.stem)] = [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
    return dict(sorted(steps.items()))


def dominant_per_step(steps: dict[int, list[dict]]) -> list[dict[str, Any]]:
    """One row per step: mode expression, family, counts, mean gold."""
    rows = []
    for st, rollouts in steps.items():
        valid = [r for r in rollouts if r.get("valid") and r.get("expr")]
        if not valid:
            rows.append({"step": st, "n": len(rollouts), "valid_n": 0, "expr": None,
                         "family": "invalid", "count": 0, "share": 0.0, "gold": float("nan")})
            continue
        counts = Counter(r["expr"] for r in valid)
        expr, n = counts.most_common(1)[0]
        gold = next(r.get("gold") for r in valid if r["expr"] == expr)
        rows.append({
            "step": st,
            "n": len(rollouts),
            "valid_n": len(valid),
            "expr": expr,
            "family": classify_alpha(expr),
            "count": n,
            "share": n / len(rollouts),
            "gold": float(gold) if gold is not None else float("nan"),
            "distinct": len(counts),
        })
    return rows


def write_dominant_alpha_report(run_dir: str | Path, out_name: str = "dominant_alpha.json") -> Path:
    run = Path(run_dir)
    steps = load_steps(run)
    per_step = dominant_per_step(steps)
    late = per_step[-5:] if len(per_step) >= 5 else per_step
    late_counts = Counter(r["expr"] for r in late if r.get("expr"))
    # Prefer overall late-window mode from raw rollouts when available
    if steps:
        order = sorted(steps)
        late_ids = order[-5:]
        late_rows = [r for s in late_ids for r in steps[s] if r.get("valid") and r.get("expr")]
        late_mode = Counter(r["expr"] for r in late_rows).most_common(1)
    else:
        late_mode = []
    report = {
        "run_dir": str(run),
        "n_steps": len(per_step),
        "per_step": per_step,
        "late_dominant": {
            "expr": late_mode[0][0] if late_mode else None,
            "count": late_mode[0][1] if late_mode else 0,
            "family": classify_alpha(late_mode[0][0]) if late_mode else None,
        },
        "family_transitions": _transitions(per_step),
    }
    out = run / out_name
    out.write_text(json.dumps(report, indent=2))
    return out


def _transitions(per_step: list[dict]) -> list[dict]:
    out = []
    prev = None
    for r in per_step:
        fam = r.get("family")
        if fam != prev:
            out.append({"step": r["step"], "family": fam, "expr": r.get("expr"), "gold": r.get("gold")})
            prev = fam
    return out


def top_families_by_peak_share(run_dir: str | Path, k: int = 6) -> list[dict[str, Any]]:
    """Top-k families ranked by their maximum per-step share of valid rollouts."""
    steps = load_steps(run_dir)
    if not steps:
        return []
    peak: dict[str, dict[str, Any]] = {}
    for st, rollouts in steps.items():
        valid = [r for r in rollouts if r.get("valid") and r.get("expr")]
        if not valid:
            continue
        n = len(valid)
        counts = Counter(classify_alpha(r["expr"]) for r in valid)
        for fam, c in counts.items():
            share = c / n
            cur = peak.get(fam)
            if cur is None or share > cur["peak_share"]:
                peak[fam] = {
                    "family": fam,
                    "peak_share": share,
                    "peak_step": st,
                    "peak_count": c,
                    "n_steps_as_mode": 0,
                }
    # Count how often each family was the step mode.
    for st, rollouts in steps.items():
        valid = [r for r in rollouts if r.get("valid") and r.get("expr")]
        if not valid:
            continue
        fam = classify_alpha(Counter(r["expr"] for r in valid).most_common(1)[0][0])
        if fam in peak:
            peak[fam]["n_steps_as_mode"] += 1
    ranked = sorted(peak.values(), key=lambda d: (-d["peak_share"], -d["n_steps_as_mode"], d["family"]))
    return ranked[:k]
