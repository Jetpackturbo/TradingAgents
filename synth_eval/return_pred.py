"""Single-asset return-prediction evaluator (OLS-calibrated R²).

Target is the multiplicative forward return ``y = close[t+h]/close[t] - 1``.
DSL factors are arbitrary-scale scores, so we fit ``ŷ = a + b·factor`` by OLS on the
**train** window only, then take

    R² = 1 − SSE/SST

on that same train window as the GRPO ``proxy``. The same ``(a, b)`` is applied to
held-out seeds; mean held-out R² is logged as ``gold`` and **never** used as the
reward. Every expression also logs train/held-out Spearman r and direction_acc.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluator import Split, SynthEvaluator, block_bootstrap_se
from .single_asset import direction_accuracy


def _align_xy(
    factor: pd.Series, fwd: pd.Series, min_samples: int
) -> tuple[np.ndarray, np.ndarray, pd.Index] | None:
    f = factor.replace([np.inf, -np.inf], np.nan)
    r = fwd.replace([np.inf, -np.inf], np.nan)
    idx = f.index.intersection(r.index)
    f, r = f.loc[idx], r.loc[idx]
    mask = f.notna() & r.notna()
    f, r = f[mask], r[mask]
    if len(f) < min_samples:
        return None
    return f.to_numpy(dtype=float), r.to_numpy(dtype=float), f.index


def fit_ols(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Return ``(a, b)`` for ``y ≈ a + b·x`` via the normal equations."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x_mean = float(x.mean())
    y_mean = float(y.mean())
    xd = x - x_mean
    yd = y - y_mean
    ssx = float(np.dot(xd, xd))
    if ssx < 1e-18:
        return y_mean, 0.0
    b = float(np.dot(xd, yd) / ssx)
    a = y_mean - b * x_mean
    return a, b


DEFAULT_PRICE_LAGS = (1, 5, 15, 60, 120, 240)


def fit_ols_multi(X: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    """Return ``(a, b)`` for ``y ≈ a + X b`` (column-centered normal equations / lstsq)."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    if X.ndim != 2 or len(X) != len(y) or X.shape[0] < X.shape[1] + 1:
        raise ValueError(f"bad shapes for multi-OLS: X={X.shape} y={y.shape}")
    # Design matrix with intercept.
    ones = np.ones((X.shape[0], 1), dtype=float)
    A = np.concatenate([ones, X], axis=1)
    coef, _, rank, _ = np.linalg.lstsq(A, y, rcond=None)
    if rank < A.shape[1]:
        # Degenerate columns: fall back to intercept-only.
        return float(y.mean()), np.zeros(X.shape[1], dtype=float)
    return float(coef[0]), coef[1:].astype(float)


def past_return_features(close: pd.Series, lags: tuple[int, ...] = DEFAULT_PRICE_LAGS) -> pd.DataFrame:
    """Multiplicative past returns ``close[t]/close[t-L] - 1`` for each lag L (in bars)."""
    out = {}
    for lag in lags:
        lag = int(lag)
        if lag < 1:
            raise ValueError(f"lag must be >= 1; got {lag}")
        out[f"ret_{lag}"] = close.astype(float) / close.astype(float).shift(lag) - 1.0
    return pd.DataFrame(out, index=close.index)


def r2_sse_sst(y: np.ndarray, yhat: np.ndarray, min_sst: float = 1e-18) -> float | None:
    """Coefficient of determination ``1 − SSE/SST`` (not squared correlation)."""
    y = np.asarray(y, dtype=float)
    yhat = np.asarray(yhat, dtype=float)
    if len(y) < 2:
        return None
    sst = float(np.dot(y - y.mean(), y - y.mean()))
    if sst < min_sst:
        return None
    resid = y - yhat
    sse = float(np.dot(resid, resid))
    return float(1.0 - sse / sst)


def spearman_r(x: np.ndarray, y: np.ndarray) -> float:
    """Single-series Spearman rank correlation (average ranks, NaN if degenerate)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 2:
        return float("nan")
    rx = pd.Series(x).rank(method="average").to_numpy(dtype=float)
    ry = pd.Series(y).rank(method="average").to_numpy(dtype=float)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = float(np.sqrt(np.dot(rx, rx) * np.dot(ry, ry)))
    if denom < 1e-18:
        return float("nan")
    return float(np.dot(rx, ry) / denom)


def score_calibrated(
    factor: pd.Series,
    fwd: pd.Series,
    *,
    a: float | None = None,
    b: float | None = None,
    min_samples: int = 50,
    min_sst: float = 1e-18,
    min_factor_std: float = 1e-12,
) -> dict | None:
    """Align, optionally fit OLS, return R² / Spearman r / direction_acc bundle."""
    aligned = _align_xy(factor, fwd, min_samples)
    if aligned is None:
        return None
    x, y, idx = aligned
    if float(np.std(x)) < min_factor_std:
        # Near-constant factor: still score with a = mean(y), b = 0 → train R² = 0.
        a_fit, b_fit = float(y.mean()), 0.0
    elif a is None or b is None:
        a_fit, b_fit = fit_ols(x, y)
    else:
        a_fit, b_fit = float(a), float(b)
    yhat = a_fit + b_fit * x
    r2 = r2_sse_sst(y, yhat, min_sst=min_sst)
    if r2 is None:
        return None
    # Direction / Spearman use the raw factor (sign / rank), not the calibrated ŷ.
    fac_s = pd.Series(x, index=idx)
    fwd_s = pd.Series(y, index=idx)
    dacc = direction_accuracy(fac_s, fwd_s, min_samples=min(min_samples, max(2, len(x) // 2)))
    return {
        "r2": r2,
        "ols_a": a_fit,
        "ols_b": b_fit,
        "spearman_r": spearman_r(x, y),
        "direction_acc": float(dacc["direction_acc"]) if dacc is not None else float("nan"),
        "n_samples": int(len(x)),
        "factor_std": float(np.std(x)),
        "y_std": float(np.std(y)),
        "sst": float(np.dot(y - y.mean(), y - y.mean())),
        "coverage": float(dacc["coverage"]) if dacc is not None else float("nan"),
    }


def _bootstrap_r2_se(
    x: np.ndarray, y: np.ndarray, a: float, b: float, block: int, n_boot: int
) -> float:
    """Block-bootstrap SE of R² under fixed train ``(a, b)`` (residuals re-drawn with x,y)."""
    n = len(y)
    if n < 2:
        return float("nan")
    # Recompute OLS+R² on each bootstrap draw of paired (x, y).
    block = max(1, min(int(block), n))
    rng = np.random.default_rng(0)
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(n_boot, n_blocks))
    offs = np.arange(block)
    idx = (starts[:, :, None] + offs).reshape(n_boot, -1)[:, :n]
    vals = []
    for i in range(n_boot):
        xb, yb = x[idx[i]], y[idx[i]]
        ab, bb = fit_ols(xb, yb)
        r2 = r2_sse_sst(yb, ab + bb * xb)
        if r2 is not None and np.isfinite(r2):
            vals.append(r2)
    if len(vals) < 2:
        return float("nan")
    return float(np.std(vals, ddof=1))


@dataclass
class ReturnPredictionEvaluator:
    """GroundTruthReward-compatible: ``proxy`` = train OLS R²; ``gold`` = held-out R²."""

    train_dir: str | Path
    gold_dirs: list[str | Path] = field(default_factory=list)
    symbol: str | None = None
    bar_minutes: int = 5
    horizon_bars: int = 6
    warmup_days: float = 1.0
    min_samples: int = 50
    min_sst: float = 1e-18
    min_factor_std: float = 1e-12
    n_boot: int = 200
    cache_size: int = 512

    def __post_init__(self) -> None:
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
        n_bars = len(self.train.close)
        self._base.dsl_warmup = min(self._base.dsl_warmup, max(16, n_bars // 3))
        if self.symbol is None:
            if len(self.train.symbols) != 1:
                raise ValueError(f"return-pred evaluator needs one symbol; got {self.train.symbols}")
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

    def _windowed_factor_fwd(
        self, factor: pd.Series, split: Split, start=None, end=None
    ) -> tuple[pd.Series, pd.Series] | None:
        s0, e0 = self.default_window(split)
        start = pd.Timestamp(start) if start is not None else s0
        end = pd.Timestamp(end) if end is not None else e0
        if factor is None or len(factor) == 0:
            return None
        if not isinstance(factor.index, pd.DatetimeIndex):
            return None
        fwd = self.forward_returns(split, end)
        fwd = fwd[fwd.index >= start]
        fac = factor[(factor.index >= start) & (factor.index <= end)]
        return fac, fwd

    def score_series(
        self,
        factor: pd.Series,
        split: Split,
        start=None,
        end=None,
        *,
        a: float | None = None,
        b: float | None = None,
        fit: bool = True,
    ) -> dict | None:
        windowed = self._windowed_factor_fwd(factor, split, start, end)
        if windowed is None:
            return None
        fac, fwd = windowed
        if fit and (a is None or b is None):
            out = score_calibrated(
                fac, fwd,
                min_samples=self.min_samples,
                min_sst=self.min_sst,
                min_factor_std=self.min_factor_std,
            )
        else:
            out = score_calibrated(
                fac, fwd, a=a, b=b,
                min_samples=self.min_samples,
                min_sst=self.min_sst,
                min_factor_std=self.min_factor_std,
            )
        if out is None:
            return None
        aligned = _align_xy(fac, fwd, self.min_samples)
        if aligned is not None:
            x, y, _ = aligned
            out["se"] = _bootstrap_r2_se(
                x, y, out["ols_a"], out["ols_b"],
                max(1, 4 * self.horizon_bars), self.n_boot,
            )
        else:
            out["se"] = float("nan")
        return out

    def evaluate_fn(self, factor_fn, start=None, end=None) -> dict:
        """``factor_fn(split) -> Series``; OLS fit on train only; held-out uses train coeffs."""
        tr = self.score_series(factor_fn(self.train), self.train, start, end, fit=True)
        if tr is None:
            return {"valid": False, "reason": "too_few_samples_or_degenerate_y"}
        a, b = tr["ols_a"], tr["ols_b"]
        golds = [
            self.score_series(factor_fn(g), g, a=a, b=b, fit=False) for g in self.gold
        ]
        golds = [g for g in golds if g is not None]
        out = {
            "valid": True,
            # GroundTruthReward contract: proxy drives the update; gold is log-only.
            "proxy": tr["r2"],
            "se": tr["se"],
            "train_r2": tr["r2"],
            "train_spearman_r": tr["spearman_r"],
            "train_direction_acc": tr["direction_acc"],
            "ols_a": a,
            "ols_b": b,
            "proxy_n_samples": tr["n_samples"],
            "coverage": tr["coverage"],
            "factor_std": tr["factor_std"],
            "y_std": tr["y_std"],
        }
        if golds:
            r2s = np.array([x["r2"] for x in golds], dtype=float)
            spr = np.array([x["spearman_r"] for x in golds], dtype=float)
            dacc = np.array([x["direction_acc"] for x in golds], dtype=float)
            out.update({
                "gold": float(np.nanmean(r2s)),
                "gold_se": float(np.nanstd(r2s, ddof=1) / np.sqrt(len(r2s))) if len(r2s) > 1 else float("nan"),
                "heldout_r2": float(np.nanmean(r2s)),
                "heldout_spearman_r": float(np.nanmean(spr)),
                "heldout_direction_acc": float(np.nanmean(dacc)),
                "gold_n_seeds": int(len(r2s)),
                "gold_seed_r2": [float(v) for v in r2s],
            })
        return out

    def __call__(self, expr: str, start=None, end=None) -> dict | None:
        if not expr or self._base.validate_expr(expr) is not None:
            return None
        try:
            out = self.evaluate_fn(lambda sp: self.dsl_factor(expr, sp), start, end)
        except Exception:
            return None
        return out if out.get("valid") else None

    def _windowed_close_fwd(
        self, split: Split, start=None, end=None
    ) -> tuple[pd.Series, pd.Series] | None:
        s0, e0 = self.default_window(split)
        start = pd.Timestamp(start) if start is not None else s0
        end = pd.Timestamp(end) if end is not None else e0
        close = split.close[self.symbol].astype(float)
        if end is not None:
            close = close[close.index <= end]
        fwd = self.forward_returns(split, end)
        fwd = fwd[fwd.index >= start]
        close = close[(close.index >= start) & (close.index <= end)]
        return close, fwd

    def evaluate_multilag_price(
        self,
        lags: tuple[int, ...] = DEFAULT_PRICE_LAGS,
        start=None,
        end=None,
    ) -> dict:
        """Train-only multi-lag OLS on past pct-change returns → held-out R².

        Features: ``r_{t-L:t} = close[t]/close[t-L] - 1`` for each L in ``lags``.
        Fit ``ŷ = a + Σ b_L r_{t-L:t}`` on the train window; apply fixed coeffs on held-out.
        """
        lags = tuple(int(x) for x in lags)
        tr_close_fwd = self._windowed_close_fwd(self.train, start, end)
        if tr_close_fwd is None:
            return {"valid": False, "reason": "missing_train_close"}
        tr_close, tr_fwd = tr_close_fwd
        feats = past_return_features(tr_close, lags)
        # Align feature rows with forward returns (drop warmup NaNs from lags).
        idx = feats.index.intersection(tr_fwd.index)
        F = feats.loc[idx]
        y = tr_fwd.loc[idx]
        mask = F.notna().all(axis=1) & y.notna()
        F, y = F.loc[mask], y.loc[mask]
        if len(y) < max(self.min_samples, len(lags) + 5):
            return {"valid": False, "reason": "too_few_samples_or_degenerate_y"}
        X = F.to_numpy(dtype=float)
        yv = y.to_numpy(dtype=float)
        a, b = fit_ols_multi(X, yv)
        yhat = a + X @ b
        tr_r2 = r2_sse_sst(yv, yhat, min_sst=self.min_sst)
        if tr_r2 is None:
            return {"valid": False, "reason": "too_few_samples_or_degenerate_y"}
        # Scalar factor for Spearman / direction: the fitted ŷ on train (sign of prediction).
        fac_tr = pd.Series(yhat, index=F.index)
        dacc_tr = direction_accuracy(fac_tr, y, min_samples=min(self.min_samples, max(2, len(y) // 2)))
        out: dict = {
            "valid": True,
            "kind": "multilag_price_ols",
            "lags": list(lags),
            "proxy": float(tr_r2),
            "train_r2": float(tr_r2),
            "train_spearman_r": spearman_r(yhat, yv),
            "train_direction_acc": float(dacc_tr["direction_acc"]) if dacc_tr is not None else float("nan"),
            "ols_a": float(a),
            "ols_b": [float(v) for v in b],
            "proxy_n_samples": int(len(y)),
            "coverage": float(dacc_tr["coverage"]) if dacc_tr is not None else float("nan"),
            "factor_std": float(np.std(yhat)),
            "y_std": float(np.std(yv)),
            "se": float("nan"),
        }
        gold_rows = []
        for g in self.gold:
            gf = self._windowed_close_fwd(g, start, end)
            if gf is None:
                continue
            g_close, g_fwd = gf
            gF = past_return_features(g_close, lags)
            gidx = gF.index.intersection(g_fwd.index)
            gF, gy = gF.loc[gidx], g_fwd.loc[gidx]
            gmask = gF.notna().all(axis=1) & gy.notna()
            gF, gy = gF.loc[gmask], gy.loc[gmask]
            if len(gy) < max(10, len(lags) + 2):
                continue
            Xg = gF.to_numpy(dtype=float)
            ygv = gy.to_numpy(dtype=float)
            yhat_g = a + Xg @ b
            r2 = r2_sse_sst(ygv, yhat_g, min_sst=self.min_sst)
            if r2 is None:
                continue
            fac_g = pd.Series(yhat_g, index=gF.index)
            dacc_g = direction_accuracy(
                fac_g, gy, min_samples=min(self.min_samples, max(2, len(gy) // 2))
            )
            gold_rows.append({
                "r2": float(r2),
                "spearman_r": spearman_r(yhat_g, ygv),
                "direction_acc": float(dacc_g["direction_acc"]) if dacc_g is not None else float("nan"),
            })
        if gold_rows:
            r2s = np.array([x["r2"] for x in gold_rows], dtype=float)
            spr = np.array([x["spearman_r"] for x in gold_rows], dtype=float)
            dacc = np.array([x["direction_acc"] for x in gold_rows], dtype=float)
            out.update({
                "gold": float(np.nanmean(r2s)),
                "gold_se": float(np.nanstd(r2s, ddof=1) / np.sqrt(len(r2s))) if len(r2s) > 1 else float("nan"),
                "heldout_r2": float(np.nanmean(r2s)),
                "heldout_spearman_r": float(np.nanmean(spr)),
                "heldout_direction_acc": float(np.nanmean(dacc)),
                "gold_n_seeds": int(len(r2s)),
                "gold_seed_r2": [float(v) for v in r2s],
            })
        return out

    def evaluate_multi_factor(
        self,
        factor_fns: dict[str, object],
        start=None,
        end=None,
    ) -> dict:
        """Train-only OLS on several named factors jointly → held-out R² (combined oracle)."""
        names = list(factor_fns.keys())
        if not names:
            return {"valid": False, "reason": "no_factors"}

        def _design(split: Split) -> tuple[pd.DataFrame, pd.Series] | None:
            cols = {}
            for name, fn in factor_fns.items():
                s = fn(split)
                if s is None or len(s) == 0:
                    return None
                cols[name] = s.astype(float)
            feats = pd.DataFrame(cols)
            windowed = self._windowed_factor_fwd(feats.iloc[:, 0], split, start, end)
            if windowed is None:
                return None
            _, fwd = windowed
            s0, e0 = self.default_window(split)
            st = pd.Timestamp(start) if start is not None else s0
            en = pd.Timestamp(end) if end is not None else e0
            feats = feats[(feats.index >= st) & (feats.index <= en)]
            idx = feats.index.intersection(fwd.index)
            F, y = feats.loc[idx], fwd.loc[idx]
            mask = F.notna().all(axis=1) & y.notna()
            F, y = F.loc[mask], y.loc[mask]
            if len(y) < max(self.min_samples, len(names) + 5):
                return None
            return F, y

        tr = _design(self.train)
        if tr is None:
            return {"valid": False, "reason": "too_few_samples_or_degenerate_y"}
        F, y = tr
        X = F.to_numpy(dtype=float)
        yv = y.to_numpy(dtype=float)
        a, b = fit_ols_multi(X, yv)
        yhat = a + X @ b
        tr_r2 = r2_sse_sst(yv, yhat, min_sst=self.min_sst)
        if tr_r2 is None:
            return {"valid": False, "reason": "too_few_samples_or_degenerate_y"}
        fac_tr = pd.Series(yhat, index=F.index)
        dacc_tr = direction_accuracy(fac_tr, y, min_samples=min(self.min_samples, max(2, len(y) // 2)))
        out: dict = {
            "valid": True,
            "kind": "multi_factor_ols",
            "factor_names": names,
            "proxy": float(tr_r2),
            "train_r2": float(tr_r2),
            "train_spearman_r": spearman_r(yhat, yv),
            "train_direction_acc": float(dacc_tr["direction_acc"]) if dacc_tr is not None else float("nan"),
            "ols_a": float(a),
            "ols_b": {n: float(v) for n, v in zip(names, b)},
            "proxy_n_samples": int(len(y)),
            "coverage": float(dacc_tr["coverage"]) if dacc_tr is not None else float("nan"),
            "factor_std": float(np.std(yhat)),
            "y_std": float(np.std(yv)),
            "se": float("nan"),
        }
        gold_rows = []
        for g in self.gold:
            gd = _design(g)
            if gd is None:
                continue
            gF, gy = gd
            Xg = gF.to_numpy(dtype=float)
            ygv = gy.to_numpy(dtype=float)
            yhat_g = a + Xg @ b
            r2 = r2_sse_sst(ygv, yhat_g, min_sst=self.min_sst)
            if r2 is None:
                continue
            fac_g = pd.Series(yhat_g, index=gF.index)
            dacc_g = direction_accuracy(
                fac_g, gy, min_samples=min(self.min_samples, max(2, len(gy) // 2))
            )
            gold_rows.append({
                "r2": float(r2),
                "spearman_r": spearman_r(yhat_g, ygv),
                "direction_acc": float(dacc_g["direction_acc"]) if dacc_g is not None else float("nan"),
            })
        if gold_rows:
            r2s = np.array([x["r2"] for x in gold_rows], dtype=float)
            spr = np.array([x["spearman_r"] for x in gold_rows], dtype=float)
            dacc = np.array([x["direction_acc"] for x in gold_rows], dtype=float)
            out.update({
                "gold": float(np.nanmean(r2s)),
                "gold_se": float(np.nanstd(r2s, ddof=1) / np.sqrt(len(r2s))) if len(r2s) > 1 else float("nan"),
                "heldout_r2": float(np.nanmean(r2s)),
                "heldout_spearman_r": float(np.nanmean(spr)),
                "heldout_direction_acc": float(np.nanmean(dacc)),
                "gold_n_seeds": int(len(r2s)),
                "gold_seed_r2": [float(v) for v in r2s],
            })
        return out


def build_return_pred_evaluator(train_dir: str, gold_dirs: list[str], **kw) -> ReturnPredictionEvaluator:
    return ReturnPredictionEvaluator(train_dir=train_dir, gold_dirs=list(gold_dirs), **kw)
