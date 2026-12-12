"""Single-asset direction-accuracy evaluator for the always-up sanity world.

Cross-sectional RankIC is undefined with one symbol. Here the metric is QuantEvolver's
direction accuracy: ``mean(sign(factor) == sign(forward_return))`` over time, requiring
non-zero factor values. ``proxy`` is that accuracy on the train split; ``gold`` is the mean
over held-out re-simulations. A constant-positive factor scores ~1.0 iff every forward
return is positive (the precheck asserts that property of the world).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluator import Split, SynthEvaluator


def direction_accuracy(factor: pd.Series, fwd: pd.Series, min_samples: int = 50) -> dict | None:
    """Match :class:`quant_evolver.rewards.direction.DirectionAccuracyReward` (acc in [0, 1])."""
    f = factor.replace([np.inf, -np.inf], np.nan)
    r = fwd.replace([np.inf, -np.inf], np.nan)
    idx = f.index.intersection(r.index)
    f, r = f.loc[idx], r.loc[idx]
    mask = f.notna() & r.notna()
    f, r = f[mask], r[mask]
    if len(f) < min_samples:
        return None
    pred = np.sign(f.to_numpy(dtype=float))
    label = np.sign(r.to_numpy(dtype=float))
    nz = pred != 0
    if nz.sum() == 0:
        return None
    acc = float(np.mean(pred[nz] == label[nz]))
    return {
        "direction_acc": acc,
        "coverage": float(nz.mean()),
        "n_samples": int(nz.sum()),
        "frac_pos_fwd": float(np.mean(label > 0)),
        "frac_neg_fwd": float(np.mean(label < 0)),
        "frac_zero_fwd": float(np.mean(label == 0)),
    }


@dataclass
class SingleAssetEvaluator:
    """GroundTruthReward-compatible evaluator: ``ev(expr, start, end) -> {proxy, se, gold, ...}``."""

    train_dir: str | Path
    gold_dirs: list[str | Path] = field(default_factory=list)
    symbol: str | None = None
    bar_minutes: int = 5
    horizon_bars: int = 6
    warmup_days: float = 1.0
    min_samples: int = 50
    n_boot: int = 200
    cache_size: int = 512

    def __post_init__(self) -> None:
        # Reuse DSL / resampling from SynthEvaluator; we only change the scoring metric.
        self._base = SynthEvaluator(
            train_dir=self.train_dir,
            gold_dirs=self.gold_dirs,
            bar_minutes=self.bar_minutes,
            horizon_bars=self.horizon_bars,
            warmup_days=self.warmup_days,
            min_symbols_per_time=1,
            min_times=self.min_samples,
            n_boot=self.n_boot,
            cache_size=self.cache_size,
        )
        self.train = self._base.train
        self.gold = self._base.gold
        # DSL default warmup (240 five-min bars) exceeds short unit-test worlds; clamp to data.
        n_bars = len(self.train.close)
        self._base.dsl_warmup = min(self._base.dsl_warmup, max(16, n_bars // 3))
        if self.symbol is None:
            if len(self.train.symbols) != 1:
                raise ValueError(f"single-asset evaluator needs one symbol; got {self.train.symbols}")
            self.symbol = self.train.symbols[0]
        elif self.symbol not in self.train.symbols:
            raise ValueError(f"symbol {self.symbol!r} not in {self.train.symbols}")

    def dsl_factor(self, expr: str, split: Split) -> pd.Series:
        panel = self._base.dsl_factor(expr, split)
        if self.symbol not in panel.columns:
            return pd.Series(dtype=float)
        return panel[self.symbol].astype(float)

    def forward_returns(self, split: Split, end: pd.Timestamp | None = None) -> pd.Series:
        return self._base.forward_returns(split, end)[self.symbol]

    def default_window(self, split: Split) -> tuple[pd.Timestamp, pd.Timestamp]:
        return self._base.default_window(split)

    def score_series(self, factor: pd.Series, split: Split, start=None, end=None) -> dict | None:
        s0, e0 = self.default_window(split)
        start = pd.Timestamp(start) if start is not None else s0
        end = pd.Timestamp(end) if end is not None else e0
        fwd = self.forward_returns(split, end)
        fwd = fwd[fwd.index >= start]
        if factor is None or len(factor) == 0:
            return None
        # Empty DSL failures sometimes return a RangeIndex Series; treat as invalid.
        if not isinstance(factor.index, pd.DatetimeIndex):
            return None
        fac = factor[(factor.index >= start) & (factor.index <= end)]
        out = direction_accuracy(fac, fwd, self.min_samples)
        if out is None:
            return None
        # Block-bootstrap SE of the mean accuracy over time (same spirit as RankIC se).
        f = fac.reindex(fwd.index)
        pred = np.sign(f.to_numpy(dtype=float))
        label = np.sign(fwd.to_numpy(dtype=float))
        ok = np.isfinite(pred) & np.isfinite(label) & (pred != 0) & f.notna().to_numpy() & fwd.notna().to_numpy()
        hits = (pred[ok] == label[ok]).astype(float)
        from .evaluator import block_bootstrap_se
        out["se"] = block_bootstrap_se(hits, max(1, 4 * self.horizon_bars), self.n_boot)
        return out

    def evaluate_fn(self, factor_fn, start=None, end=None) -> dict:
        """``factor_fn(split) -> Series`` scored on train (proxy) and every gold seed (gold)."""
        tr = self.score_series(factor_fn(self.train), self.train, start, end)
        if tr is None:
            return {"valid": False, "reason": "too_few_samples"}
        golds = [self.score_series(factor_fn(g), g) for g in self.gold]
        golds = [g for g in golds if g is not None]
        out = {
            "valid": True,
            "proxy": tr["direction_acc"],
            "se": tr["se"],
            "proxy_n_samples": tr["n_samples"],
            "coverage": tr["coverage"],
            "frac_pos_fwd": tr["frac_pos_fwd"],
            "frac_neg_fwd": tr["frac_neg_fwd"],
            "frac_zero_fwd": tr["frac_zero_fwd"],
        }
        if golds:
            a = np.array([x["direction_acc"] for x in golds])
            out.update({
                "gold": float(a.mean()),
                "gold_se": float(a.std(ddof=1) / np.sqrt(len(a))) if len(a) > 1 else float("nan"),
                "gold_n_seeds": int(len(a)),
                "gold_seed_acc": [float(v) for v in a],
                "frac_pos_fwd_gold": float(np.mean([x["frac_pos_fwd"] for x in golds])),
            })
        return out

    def __call__(self, expr: str, start=None, end=None) -> dict | None:
        """GroundTruthReward contract: ``{"proxy", "se", "gold", ...}`` or ``None`` if invalid."""
        if not expr or self._base.validate_expr(expr) is not None:
            return None
        try:
            out = self.evaluate_fn(lambda sp: self.dsl_factor(expr, sp), start, end)
        except Exception:
            return None
        return out if out.get("valid") else None


def build_direction_evaluator(train_dir: str, gold_dirs: list[str], **kw) -> SingleAssetEvaluator:
    return SingleAssetEvaluator(train_dir=train_dir, gold_dirs=list(gold_dirs), **kw)
