"""Unit tests for portfolio-memo parsing and pass rules (no GPU)."""

from __future__ import annotations

from synth_eval.portfolio_memo import (
    MemoContext,
    build_judge_messages,
    build_writer_messages,
    memo_verdict,
    parse_judge,
    parse_memo,
)


GOOD_MEMO = """
<analysis>
Close versus a short VWAP lag captures mean reversion after volume piles up on the prior
plateau. When price sits above the lagged VWAP, the next half-hour flip is typically down,
so we fade the deviation rather than chase matching-window momentum, which is anti-aligned
in this square-wave regime. The seven-bar VWAP and twelve-bar close window line up with the
planted thirty-minute horizon without leaning on always-long bias.
</analysis>
<risk_limits>
- Max gross 5% NAV; single-name cap 2% NAV.
- Daily loss kill-switch: −25 bps NAV → flatten and disable until next session.
- Max hold 60 minutes (2× signal horizon); target turnover ≤ 8 round-trips/day.
- Disable if 30m realized vol > 2× trailing 5-day vol or if bar volume is zero for >15 minutes.
</risk_limits>
"""


def test_parse_memo_ok():
    m = parse_memo(GOOD_MEMO)
    assert m.valid_structure
    assert "VWAP" in m.analysis or "vwap" in m.analysis.lower() or "Close" in m.analysis
    assert "kill-switch" in m.risk_limits.lower() or "5%" in m.risk_limits


def test_parse_memo_missing_tags():
    m = parse_memo("just some prose without tags")
    assert not m.valid_structure


def test_writer_prompt_contains_expr():
    ctx = MemoContext(
        expr="neg(sub(last(close(12)), vwap(7)))",
        family="vwap deviation",
        direction_acc=0.98,
        train_direction_acc=0.97,
        horizon_minutes=30,
        bar_minutes=5,
        symbol="S00",
        scenario="vwap square-wave",
        world_kind="vwap_reversion",
        oracle_name="vwap_deviation",
        oracle_acc=0.99,
        decoy_note="momentum is a decoy",
    )
    msgs = build_writer_messages(ctx)
    blob = msgs[-1]["content"]
    assert "<expr>neg(sub(last(close(12)), vwap(7)))</expr>" in blob
    assert "<risk_limits>" in blob
    assert "Train-split direction accuracy" in blob
    assert "Held-out direction accuracy" in blob
    # Writer must stay blind to planted labels even when MemoContext carries them.
    low = blob.lower()
    assert "vwap_reversion" not in low
    assert "vwap square-wave" not in low
    assert "alpha family" not in low
    assert "reference oracle" not in low
    assert "vwap_deviation" not in low
    assert "decoy" not in low
    assert "oracle_name" not in ctx.writer_view()
    assert "decoy_note" not in ctx.writer_view()


def test_judge_pass_and_fail():
    good = parse_judge(
        '{"economic_plausibility":5,"specificity":4,"risk_limits_quality":5,'
        '"failure_modes":4,"portfolio_fit":4,"mean":4.4,"pass":true,'
        '"rationale":"Solid mechanism and numeric limits."}'
    )
    assert good["parse_ok"] and good["pass"] and abs(good["mean"] - 4.4) < 1e-6

    bad = parse_judge(
        '{"economic_plausibility":2,"specificity":2,"risk_limits_quality":1,'
        '"failure_modes":2,"portfolio_fit":2,"mean":1.8,"pass":true,'
        '"rationale":"Model incorrectly claims pass."}'
    )
    # auto_pass false (dim<2 and mean low) overrides model pass
    assert bad["parse_ok"] and not bad["pass"]


def test_verdict_requires_structure_and_judge():
    m = parse_memo(GOOD_MEMO)
    j = parse_judge(
        '{"economic_plausibility":4,"specificity":4,"risk_limits_quality":4,'
        '"failure_modes":4,"portfolio_fit":4,"mean":4.0,"pass":true,"rationale":"ok"}'
    )
    assert memo_verdict(m, j)["verdict"] == "PASS"
    empty = parse_memo("")
    assert memo_verdict(empty, j)["verdict"] == "FAIL"


def test_judge_messages_include_memo():
    ctx = MemoContext("e", "f", 0.9, 30, 5, "S00", "sc")
    m = parse_memo(GOOD_MEMO)
    msgs = build_judge_messages(ctx, m)
    assert "risk_limits_quality" in msgs[-1]["content"]
    assert m.analysis[:40] in msgs[-1]["content"]
