"""Detect scenario / family / planted-feature leaks in policy and memo-writer prompts.

Standing rule: when testing the framework, the model under test (GRPO policy or
memo writer) must not see world names, scenario names, family labels, oracle /
decoy names, or text that points at the planted feature. The judge may see those.
"""

from __future__ import annotations

import re
from typing import Iterable

# World / kind / family labels that must never appear in policy or writer prompts.
FORBIDDEN_LABELS: tuple[str, ...] = (
    "vwap_reversion",
    "vwap_deviation",
    "book_pressure",
    "book_order_flow",
    "book_imbalance",
    "book_impulse",
    "book_ramp",
    "uwtc_resting",
    "uwtc_noisy",
    "momentum_persist",
    "square_revert",
    "square-wave",
    "square-waves",
    "square-reverts",
    "always-up",
    "always_up",
    "resting_up",
    "resting_mom",
    "resting_vwap",
    "resting_book",
)

# Phrases that name the planted mechanism or tell the model what to emit.
FORBIDDEN_HINT_PHRASES: tuple[str, ...] = (
    "planted signal",
    "planted feature",
    "is a decoy",
    "are a decoy",
    "close momentum is a decoy",
    "matching-window momentum of close is a decoy",
    "prefer vwap",
    "prefer buy_orders",
    "emit close-vs-vwap",
    "emit buy-vs-sell",
    "emit a matching-window momentum",
    "emit an always-positive",
    "price only goes up",
    "next-window return equals the previous-window",
    "fair price is flat then jumps",
    "volume piles up late",
    "one-sided impulse",
    "one-sided limit-order",
    "reference oracle",
    "alpha family label",
    "world / scenario",
    "seed family:",
    "seed name:",
    "mutation hints:",
)

# Writer-only: judge may include these; writer must not.
WRITER_FORBIDDEN_EXTRA: tuple[str, ...] = (
    "decoys / contrasts",
    "oracle (",
    "oracle_name",
    "oracle_acc",
    "oracle performance",
    "reference oracle",
    "family:",
    "scenario:",
    "decoy_note",
    "always-long=",
    "matching-window momentum held-out",
)

# Tokens that mean planted-oracle / decoy *performance* reached a model-under-test prompt.
ORACLE_DECOY_FIELD_MARKERS: tuple[str, ...] = (
    "oracle_name",
    "oracle_acc",
    "oracle_gold",
    "decoy_note",
    "reference oracle",
    "decoys / contrasts",
)


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower())


def find_prompt_leaks(
    text: str,
    *,
    role: str = "policy",
    extra_forbidden: Iterable[str] = (),
) -> list[str]:
    """Return list of forbidden substrings found in ``text`` (case-insensitive)."""
    blob = _normalize(text)
    hits: list[str] = []
    for s in FORBIDDEN_LABELS:
        if s.lower() in blob:
            hits.append(s)
    for s in FORBIDDEN_HINT_PHRASES:
        if s.lower() in blob:
            hits.append(s)
    if role == "writer":
        for s in WRITER_FORBIDDEN_EXTRA:
            if s.lower() in blob:
                hits.append(s)
    for s in extra_forbidden:
        if s and s.lower() in blob:
            hits.append(s)
    # De-dupe preserving order.
    seen: set[str] = set()
    out: list[str] = []
    for h in hits:
        if h not in seen:
            seen.add(h)
            out.append(h)
    return out


def assert_no_leaks(text: str, *, role: str = "policy", where: str = "prompt") -> None:
    hits = find_prompt_leaks(text, role=role)
    if hits:
        raise AssertionError(f"{where} ({role}) leaks forbidden tokens: {hits}")


def messages_blob(messages: list[dict[str, str]]) -> str:
    return "\n".join(m.get("content", "") for m in messages)


def find_oracle_decoy_fields(text: str) -> list[str]:
    """Return markers that indicate planted-oracle or decoy performance leaked into text."""
    blob = _normalize(text)
    return [m for m in ORACLE_DECOY_FIELD_MARKERS if m.lower() in blob]
