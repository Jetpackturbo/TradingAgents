"""Marginal / incremental train R² reward for diversity-seeking GRPO (variant only).

Baseline ``GroundTruthReward`` + ``ReturnPredictionEvaluator`` is unchanged.
This module scores each valid expression as an R²-derived reward that prefers
factors which improve a running multi-factor train-OLS archive:

    reward = (1 - alpha) * R2_standalone + alpha * max(0, R2(archive ∪ {f}) - R2(archive))

All R² values are 1 − SSE/SST on multiplicative forward returns after train-only
OLS. Held-out metrics are logged only (same as baseline). Invalid expressions
still receive ``invalid_score`` (default −1).

The archive admits a factor when its standalone train R² exceeds ``admit_min_r2``
and its absolute Pearson correlation with every archived column is below
``admit_max_corr`` (so near-duplicates do not crowd the archive).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import torch

from quant_evolver.dsl.compiler import extract_expr
from quant_evolver.rft.gt_reward import EXTRA_KEYS, load_evaluator

from .return_pred import ReturnPredictionEvaluator, fit_ols_multi, r2_sse_sst


def _pearson_abs(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if len(a) < 2 or len(b) < 2:
        return 1.0
    a = a - a.mean()
    b = b - b.mean()
    da = float(np.dot(a, a))
    db = float(np.dot(b, b))
    if da < 1e-18 or db < 1e-18:
        return 1.0
    return abs(float(np.dot(a, b) / np.sqrt(da * db)))


@dataclass
class FactorArchive:
    """Train-window factor columns for multi-factor OLS marginal R²."""

    max_size: int = 8
    admit_min_r2: float = 0.05
    admit_max_corr: float = 0.92
    names: list[str] = field(default_factory=list)
    columns: list[np.ndarray] = field(default_factory=list)  # each shape (n,)
    y: np.ndarray | None = None
    index: pd.Index | None = None

    def joint_r2(self, extra: np.ndarray | None = None) -> float:
        """R² of OLS on archive columns (+ optional extra), fit on ``self.y``."""
        if self.y is None:
            return 0.0
        cols = list(self.columns)
        if extra is not None:
            cols.append(np.asarray(extra, dtype=float))
        if not cols:
            return 0.0
        X = np.column_stack(cols)
        y = self.y
        if X.shape[0] != len(y) or X.shape[0] < X.shape[1] + 2:
            return 0.0
        try:
            a, b = fit_ols_multi(X, y)
        except ValueError:
            return 0.0
        yhat = a + X @ b
        r2 = r2_sse_sst(y, yhat)
        return float(r2) if r2 is not None and np.isfinite(r2) else 0.0

    def ensure_y(self, y: np.ndarray, index: pd.Index) -> None:
        if self.y is None:
            self.y = np.asarray(y, dtype=float)
            self.index = index

    def try_admit(self, name: str, col: np.ndarray, standalone_r2: float) -> bool:
        if standalone_r2 < self.admit_min_r2:
            return False
        col = np.asarray(col, dtype=float)
        if self.y is not None and len(col) != len(self.y):
            return False
        for existing in self.columns:
            if _pearson_abs(col, existing) >= self.admit_max_corr:
                return False
        if len(self.columns) >= self.max_size:
            # Drop weakest (lowest |corr| with y → lowest standalone proxy among archived
            # is approximate; drop first).
            self.names.pop(0)
            self.columns.pop(0)
        self.names.append(name)
        self.columns.append(col.copy())
        return True


def aligned_factor_and_y(
    ev: ReturnPredictionEvaluator,
    expr: str,
    start=None,
    end=None,
) -> tuple[np.ndarray, np.ndarray, pd.Index, dict] | None:
    """Return (x, y, index, score_dict) on the train window, or None if invalid."""
    out = ev(expr, start, end)
    if out is None or not out.get("valid", True):
        return None
    fac = ev.dsl_factor(expr, ev.train)
    windowed = ev._windowed_factor_fwd(fac, ev.train, start, end)
    if windowed is None:
        return None
    fac_w, fwd = windowed
    from .return_pred import _align_xy

    aligned = _align_xy(fac_w, fwd, ev.min_samples)
    if aligned is None:
        return None
    x, y, idx = aligned
    return x, y, idx, out


class MarginalR2Reward:
    """GroundTruth-compatible reward: blended standalone + marginal train R²."""

    def __init__(
        self,
        tokenizer,
        evaluator: ReturnPredictionEvaluator,
        *,
        invalid_score: float = -1.0,
        alpha: float = 0.7,
        archive_max_size: int = 8,
        admit_min_r2: float = 0.05,
        admit_max_corr: float = 0.92,
        workers: int = 1,
    ):
        self.tok = tokenizer
        self.ev = evaluator
        self.invalid = float(invalid_score)
        self.alpha = float(alpha)
        self.archive = FactorArchive(
            max_size=int(archive_max_size),
            admit_min_r2=float(admit_min_r2),
            admit_max_corr=float(admit_max_corr),
        )
        # workers kept for API parity; archive updates require serial scoring.
        self.workers = 1

    @staticmethod
    def _extra(data, key, default=None):
        ex = data.non_tensor_batch.get("extra_info")
        if ex is None:
            return [default] * len(data)
        return [(e or {}).get(key, default) for e in ex]

    def _decode(self, data) -> list[str]:
        resp = data.batch["responses"]
        mask = data.batch["attention_mask"][:, data.batch["prompts"].shape[-1] :]
        return [
            self.tok.decode(resp[i][mask[i].bool()].tolist(), skip_special_tokens=True)
            for i in range(resp.shape[0])
        ]

    def __call__(self, data, return_dict: bool = False):
        R = torch.zeros_like(data.batch["responses"], dtype=torch.float32)
        plen = data.batch["prompts"].shape[-1]
        rlen = data.batch["attention_mask"][:, plen:].sum(dim=1)
        texts = self._decode(data)
        starts, ends = self._extra(data, "start_date"), self._extra(data, "end_date")
        extra = {k: [] for k in EXTRA_KEYS}
        extra["marginal_r2"] = []
        extra["archive_r2"] = []
        extra["joint_r2"] = []
        extra["reward_blended"] = []
        scores: list[float] = []

        for i, text in enumerate(texts):
            expr = extract_expr(text)
            start, end = starts[i], ends[i]
            packed = aligned_factor_and_y(self.ev, expr, start, end) if expr else None
            if packed is None:
                s = self.invalid
                scores.append(s)
                for k in EXTRA_KEYS:
                    if k == "expr":
                        extra[k].append(expr or "")
                    elif k == "valid":
                        extra[k].append(0.0)
                    elif k in ("proxy", "proxy_se"):
                        extra[k].append(s if k == "proxy" else 0.0)
                    else:
                        extra[k].append(float("nan"))
                extra["marginal_r2"].append(float("nan"))
                extra["archive_r2"].append(float("nan"))
                extra["joint_r2"].append(float("nan"))
                extra["reward_blended"].append(s)
                continue

            x, y, idx, out = packed
            self.archive.ensure_y(y, idx)
            # Re-align x onto archive index if needed (same train window → same idx).
            if self.archive.index is not None and not idx.equals(self.archive.index):
                # Intersect; drop if too short.
                common = idx.intersection(self.archive.index)
                if len(common) < self.ev.min_samples:
                    s = self.invalid
                    scores.append(s)
                    for k in EXTRA_KEYS:
                        if k == "expr":
                            extra[k].append(expr)
                        elif k == "valid":
                            extra[k].append(0.0)
                        elif k == "proxy":
                            extra[k].append(s)
                        elif k == "proxy_se":
                            extra[k].append(0.0)
                        else:
                            extra[k].append(float("nan"))
                    extra["marginal_r2"].append(float("nan"))
                    extra["archive_r2"].append(float("nan"))
                    extra["joint_r2"].append(float("nan"))
                    extra["reward_blended"].append(s)
                    continue
                pos = idx.get_indexer(common)
                x = x[pos]
                # Archive columns already on archive.index; rebuild via reindex if mismatch rare.
            standalone = float(out["proxy"])
            archive_r2 = self.archive.joint_r2(extra=None)
            joint_r2 = self.archive.joint_r2(extra=x)
            marginal = max(0.0, joint_r2 - archive_r2)
            blended = (1.0 - self.alpha) * standalone + self.alpha * marginal
            # Prefer keeping a high absolute floor so strong surrogates still compete.
            reward = float(blended)
            scores.append(reward)

            self.archive.try_admit(expr or f"f{i}", x, standalone)

            extra["expr"].append(expr)
            extra["valid"].append(1.0)
            extra["proxy"].append(standalone)  # log standalone train R²
            extra["proxy_se"].append(float(out.get("se", float("nan"))))
            extra["gold"].append(float(out.get("gold", float("nan"))))
            extra["gold_se"].append(float(out.get("gold_se", float("nan"))))
            extra["mispricing_corr"].append(float(out.get("mispricing_corr", float("nan"))))
            for k in (
                "train_r2",
                "heldout_r2",
                "train_spearman_r",
                "heldout_spearman_r",
                "train_direction_acc",
                "heldout_direction_acc",
                "ols_a",
                "ols_b",
            ):
                v = out.get(k, float("nan"))
                try:
                    extra[k].append(float(v))
                except (TypeError, ValueError):
                    extra[k].append(float("nan"))
            extra["marginal_r2"].append(marginal)
            extra["archive_r2"].append(archive_r2)
            extra["joint_r2"].append(joint_r2)
            extra["reward_blended"].append(reward)

        R[torch.arange(len(scores)), (rlen - 1).clamp(min=0)] = torch.tensor(
            scores, dtype=torch.float32
        )
        return {"reward_tensor": R, "reward_extra_info": extra} if return_dict else R


def build_marginal_r2_reward(
    tokenizer,
    *,
    train_dir: str,
    gold_dirs: list[str],
    alpha: float = 0.7,
    archive_max_size: int = 8,
    admit_min_r2: float = 0.05,
    admit_max_corr: float = 0.92,
    invalid_score: float = -1.0,
    workers: int = 1,
    **kwargs: Any,
) -> MarginalR2Reward:
    """Factory used by ``reward_impl: marginal_r2``."""
    # Strip kwargs that belong to the reward wrapper, not the evaluator.
    ev_kwargs = {
        k: v
        for k, v in kwargs.items()
        if k
        not in {
            "alpha",
            "archive_max_size",
            "admit_min_r2",
            "admit_max_corr",
            "invalid_score",
            "workers",
        }
    }
    ev = load_evaluator(
        "synth_eval.return_pred:build_return_pred_evaluator",
        {"train_dir": train_dir, "gold_dirs": gold_dirs, **ev_kwargs},
    )
    return MarginalR2Reward(
        tokenizer,
        ev,
        invalid_score=invalid_score,
        alpha=alpha,
        archive_max_size=archive_max_size,
        admit_min_r2=admit_min_r2,
        admit_max_corr=admit_max_corr,
        workers=workers,
    )
