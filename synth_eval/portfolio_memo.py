"""Portfolio-memo writer + judge prompts, parsing, and pass/fail rules.

Post-run only: GRPO stays expr-only. See SPEC.md.

Blind-testing standing rule
---------------------------
The **memo writer** is under test. It must not see oracle name/accuracy, decoy
accuracies, family labels, scenario/world names, or the planted mechanism.
Legitimate writer facts (what a real analyst would have after evaluating their
own signal):

* the policy's DSL expression
* that expression's **train-split** metric (e.g. train direction_acc)
* that expression's **held-out** metric on re-simulated seeds (normal OOS eval of
  the same formula — not an oracle/decoy contrast)
* horizon, bar size, symbol
* generic single-name market wording

Excluded from the writer (judge-only): planted oracle performance, decoy
baselines, family/scenario/world labels, mispricing vs true fair ``F``, and any
text that names the planted mechanism.

The **judge** is a grader outside the system under test and may keep oracle /
decoy / scenario / family facts to score correctness.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from typing import Any

_ANALYSIS_RE = re.compile(r"<analysis>\s*(.*?)\s*</analysis>", re.DOTALL | re.IGNORECASE)
_RISK_RE = re.compile(r"<risk_limits>\s*(.*?)\s*</risk_limits>", re.DOTALL | re.IGNORECASE)
_JSON_RE = re.compile(r"\{[\s\S]*\}")
_THINK_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)


def _strip_think(text: str) -> str:
    """Drop Qwen3 chain-of-thought blocks before parsing tagged/JSON bodies."""
    return _THINK_RE.sub("", text or "").strip()

RUBRIC_DIMENSIONS = (
    "economic_plausibility",
    "specificity",
    "risk_limits_quality",
    "failure_modes",
    "portfolio_fit",
)

PASS_MEAN = 3.5
PASS_MIN_DIM = 2

# Fields that may appear in the writer prompt / writer_context.json.
WRITER_ALLOWED_KEYS = frozenset({
    "expr",
    "train_direction_acc",
    "heldout_direction_acc",
    "horizon_minutes",
    "bar_minutes",
    "symbol",
})


@dataclass
class MemoContext:
    """Full memo context. Only a subset is shown to the writer; the rest is judge-only."""

    expr: str
    family: str
    direction_acc: float  # alias: held-out direction_acc of the policy's own expr
    horizon_minutes: int
    bar_minutes: int
    symbol: str
    scenario: str
    world_kind: str = ""
    oracle_name: str = ""
    oracle_acc: float | None = None
    decoy_note: str = ""
    train_direction_acc: float | None = None
    train_r2: float | None = None
    heldout_r2: float | None = None
    heldout_spearman_r: float | None = None

    def writer_view(self) -> dict[str, Any]:
        """Neutral facts the writer is allowed to see (no oracle / decoy / labels)."""
        held = float(self.direction_acc)
        out: dict[str, Any] = {
            "expr": self.expr,
            "heldout_direction_acc": held,
            "horizon_minutes": self.horizon_minutes,
            "bar_minutes": self.bar_minutes,
            "symbol": self.symbol,
        }
        if self.train_direction_acc is not None and np_isfinite(self.train_direction_acc):
            out["train_direction_acc"] = float(self.train_direction_acc)
        if self.train_r2 is not None and np_isfinite(self.train_r2):
            out["train_r2"] = float(self.train_r2)
        if self.heldout_r2 is not None and np_isfinite(self.heldout_r2):
            out["heldout_r2"] = float(self.heldout_r2)
        if self.heldout_spearman_r is not None and np_isfinite(self.heldout_spearman_r):
            out["heldout_spearman_r"] = float(self.heldout_spearman_r)
        return out

    def judge_only_view(self) -> dict[str, Any]:
        """Planted / contrast metadata reserved for the external grader."""
        return {
            "family": self.family,
            "world_kind": self.world_kind,
            "scenario": self.scenario,
            "oracle_name": self.oracle_name,
            "oracle_acc": self.oracle_acc,
            "decoy_note": self.decoy_note,
        }


def np_isfinite(x: float | None) -> bool:
    if x is None:
        return False
    try:
        import math
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


@dataclass
class ParsedMemo:
    raw: str
    analysis: str
    risk_limits: str
    valid_structure: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_writer_messages(ctx: MemoContext) -> list[dict[str, str]]:
    """Prompt for the post-run writer: analyst memo + risk limits (blind to planted facts)."""
    view = ctx.writer_view()
    metric_lines = []
    if "train_r2" in view:
        metric_lines.append(
            f"- Train-split R² (1 − SSE/SST after OLS ŷ=a+b·factor on the train window, "
            f"same expression): {view['train_r2']:+.4f}"
        )
    if "heldout_r2" in view:
        metric_lines.append(
            f"- Held-out R² (same train OLS coeffs on held-out re-simulations): "
            f"{view['heldout_r2']:+.4f}"
        )
    if "heldout_spearman_r" in view:
        metric_lines.append(
            f"- Held-out Spearman r (same expression vs next-horizon percent return): "
            f"{view['heldout_spearman_r']:+.4f}"
        )
    if "train_direction_acc" in view:
        metric_lines.append(
            f"- Train-split direction accuracy (sign match vs next return, same expression): "
            f"{view['train_direction_acc']:+.4f}"
        )
    metric_lines.append(
        f"- Held-out direction accuracy (sign match vs next return, same expression on "
        f"held-out re-simulations): {view['heldout_direction_acc']:+.4f}"
    )
    metrics = "\n".join(metric_lines)
    system = (
        "You are a senior quantitative portfolio manager. A research stack proposed a "
        "systematic single-name signal. Write a concise add-to-book memo a real PM would accept. "
        "You have only the expression and its own backtest metrics — no reference baselines."
    )
    user = f"""Selected systematic signal (DSL expression):
<expr>{view['expr']}</expr>

Facts you may rely on (do not invent better backtest numbers):
{metrics}
- Evaluation horizon: ~{view['horizon_minutes']} minutes ({view['bar_minutes']}-minute bars)
- Symbol / book: {view['symbol']}
- Market context: single-name timing on synthetic bar data; predict the sign of the next-horizon return.

Write ONLY these two tagged blocks (no preamble, no chain-of-thought, no <think> block):

<analysis>
1–2 paragraphs. Justify why THIS expression belongs in the portfolio: economic mechanism
implied by the operators/fields that actually appear in <expr>, and why the horizon /
lookbacks fit that edge. Infer the mechanism only from <expr> and the numeric facts above;
do not invent a named market regime. Sound like an analyst proposing capital allocation,
not a tutorial.
</analysis>

<risk_limits>
Propose concrete, implementable risk limits for running this signal, including at least:
- max gross (and net if relevant) exposure or position size rule
- per-name / concentration cap
- stop or daily loss kill-switch with a number
- max holding horizon or turnover bound tied to the ~{view['horizon_minutes']}m edge
- at least one regime / volatility / data-quality disable condition
Use short bullets or compact sentences. Numbers required.
</risk_limits>

/no_think
"""
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def build_judge_messages(ctx: MemoContext, memo: ParsedMemo) -> list[dict[str, str]]:
    """Rubric judge prompt. Judge may see oracle / decoy / scenario / family (grader-only)."""
    system = (
        "You are a risk-committee reviewer scoring a PM's add-to-book memo for a systematic "
        "factor. Be strict: punish generic boilerplate, missing numbers, and mechanisms that "
        "do not match the DSL expression. Output JSON only. Do not output <think>."
    )
    oracle_line = ""
    if ctx.oracle_name and ctx.oracle_acc is not None:
        oracle_line = (
            f"Reference oracle ({ctx.oracle_name}) held-out direction accuracy: "
            f"{ctx.oracle_acc:+.4f}\n"
        )
    decoy_line = f"Decoys / contrasts: {ctx.decoy_note}\n" if ctx.decoy_note else ""
    family_line = f"Family (eval-only label): {ctx.family}\n" if ctx.family else ""
    scenario_line = (
        f"Scenario (eval-only): {ctx.scenario or ctx.world_kind}\n"
        if (ctx.scenario or ctx.world_kind) else ""
    )
    train_line = ""
    if ctx.train_direction_acc is not None and np_isfinite(ctx.train_direction_acc):
        train_line = f"Train-split direction_acc (policy expr): {ctx.train_direction_acc:+.4f}\n"
    user = f"""Factor under review:
<expr>{ctx.expr}</expr>
{train_line}Held-out direction_acc (policy expr): {ctx.direction_acc:+.4f}
Horizon: ~{ctx.horizon_minutes} minutes
{family_line}{scenario_line}{oracle_line}{decoy_line}
Memo analysis:
{memo.analysis}

Memo risk limits:
{memo.risk_limits}

Score each dimension as an integer 1–5:
- economic_plausibility: mechanism matches the actual operators/fields in the expression
- specificity: tied to this expression and horizon, not generic quant filler
- risk_limits_quality: numeric/actionable limits with clear triggers
- failure_modes: honest about when the edge breaks
- portfolio_fit: reads like a PM memo suitable for a risk committee

Important:
- Scores MUST reflect THIS memo and THIS expression; do not emit a fixed template score vector.
- Cite at least one concrete operator/field from <expr> and one numeric claim (or its absence) in the rationale.
- Reward memos that correctly contrast decoys when decoy facts are provided; punish boilerplate risk limits that ignore the edge.
- The memo writer was NOT given scenario / family / oracle / decoy labels or oracle performance; do not punish absence of those names if the mechanism still matches <expr>.

Also set:
- pass: true iff mean(scores) >= {PASS_MEAN} AND every dimension >= {PASS_MIN_DIM}
  AND both analysis and risk_limits are non-empty
- rationale: 2–4 sentences

Return ONLY one JSON object with keys:
economic_plausibility, specificity, risk_limits_quality, failure_modes, portfolio_fit,
mean, pass, rationale

/no_think
"""
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def parse_memo(raw: str) -> ParsedMemo:
    body = _strip_think(raw or "")
    analysis_m = _ANALYSIS_RE.search(body)
    risk_m = _RISK_RE.search(body)
    analysis = (analysis_m.group(1).strip() if analysis_m else "")
    risk = (risk_m.group(1).strip() if risk_m else "")
    n_paras = len([p for p in re.split(r"\n\s*\n", analysis) if p.strip()])
    valid = bool(analysis) and bool(risk) and 1 <= n_paras <= 4 and len(analysis.split()) >= 40
    return ParsedMemo(raw=raw or "", analysis=analysis, risk_limits=risk, valid_structure=valid)


def parse_judge(raw: str) -> dict[str, Any]:
    text = _strip_think(raw or "")
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    m = _JSON_RE.search(text)
    if not m:
        return {"parse_ok": False, "pass": False, "raw": raw, "error": "no_json"}
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError as exc:
        return {"parse_ok": False, "pass": False, "raw": raw, "error": f"json:{exc}"}
    scores = {}
    for dim in RUBRIC_DIMENSIONS:
        try:
            scores[dim] = int(obj.get(dim))
        except (TypeError, ValueError):
            scores[dim] = None
    present = [scores[d] for d in RUBRIC_DIMENSIONS if isinstance(scores[d], int)]
    mean = float(sum(present) / len(present)) if present else float("nan")
    structural_ok = len(present) == len(RUBRIC_DIMENSIONS) and all(
        1 <= scores[d] <= 5 for d in RUBRIC_DIMENSIONS
    )
    auto_pass = bool(
        structural_ok
        and mean >= PASS_MEAN
        and all(scores[d] >= PASS_MIN_DIM for d in RUBRIC_DIMENSIONS)
    )
    model_pass = obj.get("pass")
    if isinstance(model_pass, str):
        model_pass = model_pass.strip().lower() in {"true", "1", "yes", "pass"}
    final_pass = bool(auto_pass if model_pass is None else (auto_pass and bool(model_pass)))
    if model_pass and not auto_pass:
        final_pass = False
    if not model_pass and auto_pass:
        final_pass = True
    return {
        "parse_ok": True,
        "pass": final_pass,
        "mean": mean,
        "scores": scores,
        "rationale": str(obj.get("rationale") or "").strip(),
        "raw": raw,
        "model_pass": model_pass,
        "auto_pass": auto_pass,
    }


def memo_verdict(memo: ParsedMemo, judge: dict[str, Any]) -> dict[str, Any]:
    ok = bool(memo.valid_structure) and bool(judge.get("pass"))
    return {
        "verdict": "PASS" if ok else "FAIL",
        "memo_structure_ok": memo.valid_structure,
        "judge_pass": bool(judge.get("pass")),
        "judge_mean": judge.get("mean"),
        "scores": judge.get("scores"),
    }


def context_from_posteval(post: dict[str, Any], pre: dict[str, Any] | None = None) -> MemoContext:
    """Build MemoContext from posteval.json (+ optional precheck.json).

    Oracle / decoy fields are loaded for the judge only; :func:`build_writer_messages`
    never surfaces them.
    """
    pre = pre or {}
    late = (post.get("summary") or {}).get("late") or {}
    tops = late.get("top_exprs") or []
    top = tops[0] if tops else {}
    expr = str(top.get("expr") or "")
    family = str(top.get("family") or late.get("dominant_family") or "")
    # Held-out metric of the *policy's own* late expression (not the planted oracle).
    acc = float(top.get("gold") if top.get("gold") is not None else late.get("gold_mean") or 0.0)
    train_acc = top.get("proxy")
    train_acc_f = float(train_acc) if train_acc is not None else None
    horizon_bars = int(pre.get("horizon_bars") or 6)
    bar_minutes = int(pre.get("bar_minutes") or 5)
    decoy = ""
    factors = pre.get("factors") or {}
    if "momentum" in factors and factors["momentum"].get("gold") is not None:
        decoy = f"matching-window momentum held-out direction_acc={factors['momentum']['gold']:+.4f}"
    if "always_long" in factors and factors["always_long"].get("gold") is not None:
        decoy = (decoy + "; " if decoy else "") + (
            f"always-long={factors['always_long']['gold']:+.4f}"
        )
    return MemoContext(
        expr=expr,
        family=family,
        direction_acc=acc,
        train_direction_acc=train_acc_f,
        horizon_minutes=horizon_bars * bar_minutes,
        bar_minutes=bar_minutes,
        symbol=str(post.get("symbol") or pre.get("symbol") or "unknown"),
        scenario="",
        world_kind=str(post.get("kind") or pre.get("kind") or ""),
        oracle_name=str(post.get("oracle_name") or ""),
        oracle_acc=(float(post["oracle_gold"]) if post.get("oracle_gold") is not None else None),
        decoy_note=decoy,
    )


def attach_own_expr_metrics(ctx: MemoContext, world_dir: str | None) -> MemoContext:
    """Fill train/held-out metrics for the policy expr only (never oracle/decoy contrasts)."""
    if not world_dir or not ctx.expr:
        return ctx
    from pathlib import Path

    root = Path(world_dir)
    train = root / "train"
    golds = sorted((root / "gold").glob("seed_*"))
    if not train.exists() or not golds:
        return ctx
    # Prefer return-pred metrics (R² + Spearman + direction); fall back to direction-only.
    try:
        from synth_eval.return_pred import ReturnPredictionEvaluator

        ev = ReturnPredictionEvaluator(train, golds, n_boot=20)
        out = ev(ctx.expr)
        if out:
            if out.get("train_r2") is not None:
                ctx.train_r2 = float(out["train_r2"])
            if out.get("heldout_r2") is not None:
                ctx.heldout_r2 = float(out["heldout_r2"])
            if out.get("heldout_spearman_r") is not None:
                ctx.heldout_spearman_r = float(out["heldout_spearman_r"])
            if out.get("train_direction_acc") is not None:
                ctx.train_direction_acc = float(out["train_direction_acc"])
            if out.get("heldout_direction_acc") is not None:
                ctx.direction_acc = float(out["heldout_direction_acc"])
            return ctx
    except Exception:
        pass
    try:
        from synth_eval.single_asset import SingleAssetEvaluator

        ev = SingleAssetEvaluator(train, golds, n_boot=20)
        out = ev(ctx.expr)
    except Exception:
        return ctx
    if not out:
        return ctx
    if out.get("proxy") is not None:
        ctx.train_direction_acc = float(out["proxy"])
    if out.get("gold") is not None:
        ctx.direction_acc = float(out["gold"])
    return ctx
