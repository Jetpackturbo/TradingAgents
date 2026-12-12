"""Regression: policy and memo-writer prompts must not leak planted labels or oracle/decoy performance."""

from __future__ import annotations

from quant_evolver.dsl import ALL_OPS
from quant_evolver.rft.prompts import build_rft_messages, dsl_help

from synth_eval.portfolio_memo import (
    MemoContext,
    build_judge_messages,
    build_writer_messages,
    parse_memo,
)
from synth_eval.prompt_hygiene import (
    assert_no_leaks,
    find_oracle_decoy_fields,
    find_prompt_leaks,
    messages_blob,
)


def _leaky_ctx() -> MemoContext:
    return MemoContext(
        expr="neg(sub(last(close(12)), vwap(7)))",
        family="vwap deviation mean-reversion (wins [7, 12])",
        direction_acc=0.9827,
        train_direction_acc=0.9810,
        horizon_minutes=30,
        bar_minutes=5,
        symbol="S00",
        scenario=(
            "fair price square-waves… emit close-vs-vwap mean-reversion; "
            "close momentum is a decoy"
        ),
        world_kind="vwap_reversion",
        oracle_name="vwap_deviation",
        oracle_acc=0.9827,
        decoy_note="matching-window momentum held-out direction_acc=+0.0169; always-long=+0.5003",
    )


def test_writer_prompt_excludes_oracle_decoy_family_scenario():
    ctx = _leaky_ctx()
    blob = messages_blob(build_writer_messages(ctx))
    assert "<expr>neg(sub(last(close(12)), vwap(7)))</expr>" in blob
    assert "+0.9827" in blob  # policy's own held-out metric is allowed
    assert "+0.9810" in blob  # policy's own train metric is allowed
    assert_no_leaks(blob, role="writer", where="writer prompt")
    assert find_oracle_decoy_fields(blob) == []
    low = blob.lower()
    assert "vwap_reversion" not in low
    assert "vwap_deviation" not in low
    assert "alpha family" not in low
    assert "world / scenario" not in low
    assert "decoy" not in low
    assert "always-long" not in low
    # Writer view must not contain judge-only keys.
    view = ctx.writer_view()
    for k in ("oracle_name", "oracle_acc", "decoy_note", "family", "scenario", "world_kind"):
        assert k not in view


def test_writer_prompt_fails_hygiene_if_oracle_injected():
    """Guard: if someone re-adds oracle text to the writer prompt, tests must fail."""
    ctx = _leaky_ctx()
    msgs = build_writer_messages(ctx)
    poisoned = msgs[-1]["content"] + "\nReference oracle (vwap_deviation) held-out: +0.9827\n"
    assert find_oracle_decoy_fields(poisoned)
    hits = find_prompt_leaks(poisoned, role="writer")
    assert hits


def test_judge_prompt_may_include_oracle_and_decoy():
    ctx = _leaky_ctx()
    memo = parse_memo(
        "<analysis>\n"
        + ("Close versus VWAP lag justifies a small sleeve for mean reversion. " * 8)
        + "\n</analysis>\n<risk_limits>\n- Max gross 3% NAV; daily kill −20 bps.\n</risk_limits>"
    )
    blob = messages_blob(build_judge_messages(ctx, memo))
    assert "vwap_deviation" in blob
    assert find_oracle_decoy_fields(blob)  # grader is allowed these


def test_nohint_ocd_policy_prompt_has_no_oracle_or_planted_labels():
    msgs = build_rft_messages(
        mode="ocd",
        seed_expr="",
        bar_minutes=5,
        seed_name="",
        family="",
        time_split="day_1",
        start_date="2020-01-02",
        end_date="2020-01-03",
        scenario="single-asset direction of the next 30-minute return on synthetic symbol S00",
        mutation_hints=[],
        reward_kind="direction",
        horizon_bars=6,
    )
    blob = messages_blob(msgs)
    assert_no_leaks(blob, role="policy", where="nohint ocd policy prompt")
    assert find_oracle_decoy_fields(blob) == []
    # Policy must never be told a planted oracle score.
    assert "0.9827" not in blob
    assert "oracle" not in blob.lower()


def test_leaky_seeded_vwap_scenario_is_detected_by_hygiene():
    leaky = (
        "single-asset direction… fair price square-waves every ~30 minutes; "
        "volume piles up late in each plateau so vwap lags — emit close-vs-vwap "
        "mean-reversion (seed: neg(sub(last(close(1)), vwap(7)))); close momentum is a decoy"
    )
    hits = find_prompt_leaks(leaky, role="policy")
    assert hits, "expected seeded VWAP scenario to be flagged as a leak"


def test_dsl_help_identical_across_worlds_and_always_lists_book_ops():
    a, b = dsl_help(), dsl_help()
    assert a == b
    assert "buy_orders" in ALL_OPS and "sell_orders" in ALL_OPS
    assert "buy_orders" in a and "sell_orders" in a
