"""Unit tests for the diversity-variant marginal R² reward (baseline untouched)."""

from __future__ import annotations

import numpy as np

from synth_eval.marginal_r2 import FactorArchive, _pearson_abs


def test_factor_archive_marginal_zero_for_duplicate():
    rng = np.random.default_rng(0)
    n = 200
    y = rng.normal(size=n)
    x1 = y + 0.1 * rng.normal(size=n)
    x_dup = x1 + 1e-6 * rng.normal(size=n)
    arch = FactorArchive(max_size=4, admit_min_r2=0.0, admit_max_corr=0.99)
    arch.ensure_y(y, index=None)  # type: ignore[arg-type]
    arch.y = y
    assert arch.try_admit("a", x1, standalone_r2=0.9)
    base = arch.joint_r2()
    joint = arch.joint_r2(extra=x_dup)
    # Near-duplicate should not raise joint R² much.
    assert joint - base < 0.02


def test_factor_archive_admits_complementary_factor():
    rng = np.random.default_rng(1)
    n = 300
    f1 = rng.normal(size=n)
    f2 = rng.normal(size=n)
    y = 0.7 * f1 + 0.7 * f2 + 0.05 * rng.normal(size=n)
    arch = FactorArchive(max_size=4, admit_min_r2=0.0, admit_max_corr=0.5)
    arch.y = y
    assert arch.try_admit("f1", f1, 0.5)
    r_before = arch.joint_r2()
    r_with = arch.joint_r2(extra=f2)
    assert r_with > r_before + 0.05
    assert arch.try_admit("f2", f2, 0.5)
    assert len(arch.columns) == 2


def test_pearson_abs_identical():
    x = np.linspace(-1, 1, 50)
    assert _pearson_abs(x, x) > 0.999
    assert _pearson_abs(x, -x) > 0.999
