"""Unit tests for OLS-calibrated return-prediction R² (1 − SSE/SST)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from synth_eval.return_pred import (
    fit_ols,
    fit_ols_multi,
    past_return_features,
    r2_sse_sst,
    score_calibrated,
    spearman_r,
)


def test_r2_perfect_fit_is_one():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    yhat = y.copy()
    assert r2_sse_sst(y, yhat) == pytest.approx(1.0)


def test_r2_mean_predictor_is_zero():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    yhat = np.full_like(y, y.mean())
    assert r2_sse_sst(y, yhat) == pytest.approx(0.0)


def test_r2_is_sse_over_sst_not_squared_corr():
    # Nonlinear relationship: Pearson r² ≠ 1−SSE/SST of a bad predictor.
    y = np.array([0.0, 1.0, 4.0, 9.0, 16.0])
    yhat = np.array([0.0, 1.0, 2.0, 3.0, 4.0])  # under-predict the parabola
    sse = float(np.sum((y - yhat) ** 2))
    sst = float(np.sum((y - y.mean()) ** 2))
    assert r2_sse_sst(y, yhat) == pytest.approx(1.0 - sse / sst)
    # Squared Pearson corr of (y, yhat) is not the definition we use.
    pearson = float(np.corrcoef(y, yhat)[0, 1])
    assert abs((1.0 - sse / sst) - pearson ** 2) > 1e-6


def test_r2_rejects_near_constant_y():
    y = np.ones(20)
    yhat = np.ones(20) * 0.5
    assert r2_sse_sst(y, yhat, min_sst=1e-12) is None


def test_ols_recovers_known_line():
    rng = np.random.default_rng(0)
    x = rng.normal(size=200)
    y = 0.5 + 2.0 * x
    a, b = fit_ols(x, y)
    assert a == pytest.approx(0.5, abs=1e-9)
    assert b == pytest.approx(2.0, abs=1e-9)


def test_ols_scale_invariance_of_r2():
    """Affine re-scaling of the factor leaves train R² unchanged after re-fit."""
    idx = pd.date_range("2020-01-01", periods=100, freq="5min")
    rng = np.random.default_rng(1)
    latent = rng.normal(size=100)
    y = 0.1 * latent + 0.01 * rng.normal(size=100)
    fwd = pd.Series(y, index=idx)
    f1 = pd.Series(latent, index=idx)
    f2 = pd.Series(3.0 * latent - 7.0, index=idx)
    f3 = pd.Series(-0.5 * latent + 1.0, index=idx)
    s1 = score_calibrated(f1, fwd, min_samples=20)
    s2 = score_calibrated(f2, fwd, min_samples=20)
    s3 = score_calibrated(f3, fwd, min_samples=20)
    assert s1 is not None and s2 is not None and s3 is not None
    assert s1["r2"] == pytest.approx(s2["r2"], abs=1e-9)
    assert s1["r2"] == pytest.approx(s3["r2"], abs=1e-9)
    # Sign/scale flip changes OLS slope but not |Spearman r|.
    assert s3["ols_b"] * s1["ols_b"] < 0
    assert abs(s1["spearman_r"]) == pytest.approx(abs(s3["spearman_r"]), abs=1e-9)


def test_heldout_uses_train_coeffs_not_refit():
    idx = pd.date_range("2020-01-01", periods=80, freq="5min")
    x_tr = np.linspace(-1, 1, 80)
    y_tr = 1.0 + 2.0 * x_tr
    tr = score_calibrated(pd.Series(x_tr, index=idx), pd.Series(y_tr, index=idx), min_samples=20)
    assert tr is not None and tr["r2"] == pytest.approx(1.0)
    # Held-out x shifted; applying train (a,b) should still be perfect on the same line.
    idx2 = pd.date_range("2020-02-01", periods=80, freq="5min")
    x_ho = np.linspace(2, 4, 80)
    y_ho = 1.0 + 2.0 * x_ho
    ho = score_calibrated(
        pd.Series(x_ho, index=idx2), pd.Series(y_ho, index=idx2),
        a=tr["ols_a"], b=tr["ols_b"], min_samples=20,
    )
    assert ho is not None and ho["r2"] == pytest.approx(1.0)
    # Wrong coeffs (ŷ≡0) → R² = 1 − SSE/SST can be largely negative when y is far from 0.
    bad = score_calibrated(
        pd.Series(x_ho, index=idx2), pd.Series(y_ho, index=idx2),
        a=0.0, b=0.0, min_samples=20,
    )
    assert bad is not None and bad["r2"] < 0.0


def test_spearman_matches_monotonic():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    y = np.array([10.0, 20.0, 30.0, 40.0])
    assert spearman_r(x, y) == pytest.approx(1.0)
    assert spearman_r(x, -y) == pytest.approx(-1.0)


def test_near_constant_factor_gives_r2_zero():
    idx = pd.date_range("2020-01-01", periods=60, freq="5min")
    fac = pd.Series(np.ones(60), index=idx)
    fwd = pd.Series(np.linspace(-0.01, 0.01, 60), index=idx)
    out = score_calibrated(fac, fwd, min_samples=20, min_factor_std=1e-8)
    assert out is not None
    assert out["r2"] == pytest.approx(0.0, abs=1e-9)
    assert out["ols_b"] == pytest.approx(0.0)


def test_fit_ols_multi_recovers_plane():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(300, 3))
    b_true = np.array([0.5, -1.0, 2.0])
    y = 0.3 + X @ b_true
    a, b = fit_ols_multi(X, y)
    assert a == pytest.approx(0.3, abs=1e-8)
    np.testing.assert_allclose(b, b_true, atol=1e-8)


def test_past_return_features_lags():
    idx = pd.date_range("2020-01-01", periods=10, freq="5min")
    close = pd.Series(np.arange(1, 11, dtype=float), index=idx)
    feats = past_return_features(close, lags=(1, 2))
    assert list(feats.columns) == ["ret_1", "ret_2"]
    assert np.isnan(feats["ret_1"].iloc[0])
    assert feats["ret_1"].iloc[1] == pytest.approx(2 / 1 - 1)


def test_evaluator_on_tiny_up_world(tmp_path):
    from pathlib import Path

    from synthmarket import WorldConfig, simulate_world
    from synth_eval.return_pred import ReturnPredictionEvaluator

    worlds = Path(__file__).resolve().parents[1] / "configs" / "worlds"
    w = WorldConfig.from_yaml(worlds / "uwtc_resting_up.yaml")
    w = WorldConfig.model_validate({**w.model_dump(), "days": 1, "bars_per_day": 480})
    simulate_world(w, 11, tmp_path / "train", workers=1)
    simulate_world(w, 1011, tmp_path / "gold" / "seed_1011", workers=1)
    ev = ReturnPredictionEvaluator(
        tmp_path / "train", [tmp_path / "gold" / "seed_1011"],
        warmup_days=0.05, min_samples=20, n_boot=20,
    )
    long = ev("last(close(1))")
    assert long is not None and long["valid"]
    assert "train_r2" in long and "heldout_r2" in long
    assert "train_spearman_r" in long and "heldout_spearman_r" in long
    assert "train_direction_acc" in long and "heldout_direction_acc" in long
    assert long["proxy"] == long["train_r2"]
    assert long["gold"] == long["heldout_r2"]
    # Always-long should nail direction on the up world.
    assert long["train_direction_acc"] == pytest.approx(1.0)
    assert long["heldout_direction_acc"] == pytest.approx(1.0)
    # Invalid expr → None
    assert ev("not_a_real_dsl_fn(1)") is None
