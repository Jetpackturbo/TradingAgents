"""Ground-truth target schedules ``F_t`` (one value per output minute bar).

``F[i]`` is the target in force during bar ``i``. Schedules are generated from the
world seed before any simulation runs and are visible only to TargetTraders (through
:meth:`synthmarket.engine.EndogenousRoundEngine.target_view`) and to the truth files.
"""

from __future__ import annotations

import zlib
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict

Family = Literal[
    "random_walk", "ramp", "regime", "momentum_persist", "pressure_blocks", "square_revert",
    "mixed_impulse_vwap",
]
RelativeSignPin = Literal["none", "anti", "aligned"]


class ScheduleSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    family: Family = "random_walk"
    # Per-minute vol of log F (random_walk / regime; optional extra noise for ramp).
    # For momentum_persist: vol of the free seed segment only (first 2 * persist_bars).
    # For pressure_blocks: sets jump |Δlog F| ~ max(sigma_f*sqrt(H), 50 bps).
    sigma_f: float = 0.001
    # Per-minute drift of log F. Each symbol draws mu_i ~ N(mu, mu_std).
    mu: float = 0.0
    mu_std: float = 0.0
    # Per-symbol vol multiplier exp(sigma_dispersion * z) for heterogeneous paths.
    sigma_dispersion: float = 0.0
    # regime: drift magnitude |mu_i| ~ regime_mu * exp(0.5 z); sign flips at Poisson times.
    regime_mu: float = 2e-4
    regime_mean_bars: float = 720.0
    # momentum_persist / pressure_blocks / square_revert / mixed_impulse_vwap: H in 1-min bars
    # (30 = evaluator horizon; pressure_blocks jumps at H; square_revert flips every H).
    persist_bars: int = 30
    # pressure_blocks only: how many consecutive jumps share the same sign.
    # >1 avoids 5-min bars straddling opposite-signed blocks (near-ceiling detectability).
    sign_run: int = 1
    # Idiosyncratic per-bar Brownian vol on log F (added after the planted path).
    # Calibrate so the planted oracle's train→held-out R² hits the desired ceiling;
    # the user-facing knob is that R², not this raw sigma.
    idio_sigma: float = 0.0
    # mixed_impulse_vwap only: share of planted H-bar log-return *signal variance*
    # from the impulse (pressure_blocks) component; VWAP square component gets 1 - share.
    impulse_var_share: float = 0.8
    # mixed_impulse_vwap: bar offset of the square-wave flips relative to impulse jumps
    # (default H/2) so the two components are not collinear.
    vwap_phase_offset: int | None = None
    # mixed_impulse_vwap: pin relative initial signs of impulse vs VWAP jump trains.
    # "anti" (default) forces sign(first_I)*sign(first_V) = −1 — the regime where close
    # tracks fair and the impulse oracle's train→held-out R² is stable. "aligned" is the
    # broken regime (kept only for ablation). "none" leaves RNG as-is.
    pin_relative_signs: RelativeSignPin = "anti"


def stable_seed(*parts) -> list[int]:
    """Process-independent seed sequence (never uses Python's salted ``hash``)."""
    return [zlib.crc32(str(p).encode()) & 0xFFFFFFFF for p in parts]


def _pressure_blocks_logf_and_sign(
    spec: ScheduleSpec, f0: float, n_bars: int, seed: int, symbol: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Upcoming-jump blocks of length H (H = ``persist_bars``).

    Jumps at ``H, 2H, 3H, …``. Between jumps ``F`` is flat and ``pressure`` equals the
    sign of the *next* jump. BookBurstTrader floods that side for the whole interval, so
    every bar's next-H return includes a jump and order-flow predicts direction.

    Past returns stay ~0 inside a plateau (momentum / VWAP cannot substitute). The burst
    bot's ``persist_bars`` should match H so its active window = the full inter-jump gap.
    """
    H = int(spec.persist_bars)
    if H < 1:
        raise ValueError("persist_bars must be >= 1")
    if n_bars < 2 * H + 1:
        raise ValueError(f"n_bars={n_bars} too short for persist_bars={H} (need >= {2 * H + 1})")
    rng = np.random.default_rng(stable_seed("schedule", seed, symbol))
    sig = spec.sigma_f * float(np.exp(spec.sigma_dispersion * rng.standard_normal()))
    mu = spec.mu + spec.mu_std * float(rng.standard_normal())
    _ = mu  # reserved; jump world keeps F flat between discrete moves
    move = max(abs(sig) * np.sqrt(H), 5e-3)
    n_jumps = int(np.ceil(n_bars / H))
    run = max(1, int(getattr(spec, "sign_run", 1) or 1))
    signs = np.empty(n_jumps, dtype=float)
    s = 1.0 if rng.random() < 0.5 else -1.0
    for p in range(n_jumps):
        if p > 0 and p % run == 0:
            s = -s
        signs[p] = s
    logf = np.full(n_bars, np.nan, dtype=float)
    pressure = np.zeros(n_bars, dtype=float)
    level = np.log(f0)
    for p in range(n_jumps):
        base = p * H
        jump_bar = base + H
        s = float(signs[p])
        for t in range(base, min(jump_bar, n_bars)):
            logf[t] = level
            pressure[t] = s
        if jump_bar >= n_bars:
            break
        level = level + s * move
        if jump_bar < n_bars:
            # Jump bar itself belongs to the next plateau (pressure set in next iter).
            pass
    last = level
    for t in range(n_bars):
        if not np.isfinite(logf[t]):
            logf[t] = last
    return logf, pressure


def generate_pressure(spec: ScheduleSpec, n_bars: int, seed: int, symbol: str) -> np.ndarray:
    """Per-bar book-pressure sign for ``pressure_blocks`` / ``mixed_impulse_vwap`` (else zeros)."""
    if spec.family not in ("pressure_blocks", "mixed_impulse_vwap"):
        return np.zeros(n_bars, dtype=float)
    _, pressure = _pressure_blocks_logf_and_sign(spec, 1.0, n_bars, seed, symbol)
    return pressure


def _add_idio_brownian(logf: np.ndarray, spec: ScheduleSpec, seed: int, symbol: str) -> np.ndarray:
    """Add cumsum(idio_sigma * ε) to a planted log-F path (no-op when idio_sigma=0)."""
    sig = float(spec.idio_sigma)
    if sig <= 0.0:
        return logf
    rng = np.random.default_rng(stable_seed("schedule_idio", seed, symbol))
    shocks = sig * rng.standard_normal(len(logf))
    # Keep F[0] pinned; diffuse from bar 1 onward.
    shocks[0] = 0.0
    return logf + np.cumsum(shocks)


def _square_revert_logf(
    spec: ScheduleSpec, f0: float, n_bars: int, seed: int, symbol: str,
    *, phase_offset: int = 0, apply_idio: bool = True,
) -> np.ndarray:
    """Alternating hi/lo plateaus of length H; each plateau ends with a flip of size ``move``.

    Close tracks F via resting flow. DSL ``vwap(W)`` lags the plateau level, so
    ``neg(close - vwap)`` predicts the upcoming flip, while matching-window momentum of
    past returns is anti-aligned (it points with the *last* flip, not the next).

    ``phase_offset`` shifts plateau boundaries (used by mixed_impulse_vwap so VWAP flips
    are not collinear with impulse jumps). Idiosyncratic Brownian noise is applied when
    ``apply_idio`` and ``spec.idio_sigma > 0`` (oracle-R² ceiling knob).
    """
    H = int(spec.persist_bars)
    if H < 1:
        raise ValueError("persist_bars must be >= 1")
    if n_bars < 2 * H + 1:
        raise ValueError(f"n_bars={n_bars} too short for persist_bars={H} (need >= {2 * H + 1})")
    off = int(phase_offset) % H
    # Keep the historical seed when offset=0 so existing clean square_revert worlds stay bit-identical.
    seed_parts = ("schedule", seed, symbol) if off == 0 else ("schedule", seed, symbol, f"sqoff{off}")
    rng = np.random.default_rng(stable_seed(*seed_parts))
    sig = spec.sigma_f * float(np.exp(spec.sigma_dispersion * rng.standard_normal()))
    move = max(abs(sig) * np.sqrt(H), 5e-3)
    step_sign = 1.0 if rng.random() < 0.5 else -1.0
    if off == 0:
        logf = np.empty(n_bars, dtype=float)
        level = np.log(f0)
        n_plateaus = int(np.ceil(n_bars / H))
        for p in range(n_plateaus):
            if p > 0:
                level = level + step_sign * move
                step_sign = -step_sign
            for t in range(p * H, min((p + 1) * H, n_bars)):
                logf[t] = level
    else:
        # Virtual grid starts ``off`` bars before t=0 so boundaries fall at off, off+H, …
        n_virtual = n_bars + off
        n_plateaus = int(np.ceil(n_virtual / H))
        virt = np.empty(n_virtual, dtype=float)
        level = np.log(f0)
        for p in range(n_plateaus):
            if p > 0:
                level = level + step_sign * move
                step_sign = -step_sign
            for t in range(p * H, min((p + 1) * H, n_virtual)):
                virt[t] = level
        logf = virt[off:off + n_bars].copy()
    if apply_idio:
        logf = _add_idio_brownian(logf, spec, seed, symbol)
    return logf


def _first_jump_sign(logf: np.ndarray, *, min_move: float = 1e-4) -> float:
    """Sign of the first |Δlog F| > min_move step; 0 if none."""
    d = np.diff(np.asarray(logf, dtype=float))
    hits = np.where(np.abs(d) > min_move)[0]
    if len(hits) == 0:
        return 0.0
    return float(np.sign(d[hits[0]]))


def _mixed_component_paths(
    spec: ScheduleSpec, f0: float, n_bars: int, seed: int, symbol: str,
) -> dict[str, np.ndarray | float]:
    """Impulse / VWAP log-deviations (after sign pin) and scale weights for mixed worlds."""
    H = int(spec.persist_bars)
    share = float(spec.impulse_var_share)
    if not (0.0 < share < 1.0):
        raise ValueError(f"impulse_var_share must be in (0,1); got {share}")
    off = spec.vwap_phase_offset
    if off is None:
        off = H // 2
    off = int(off)
    log_imp, _ = _pressure_blocks_logf_and_sign(spec, f0, n_bars, seed, symbol)
    log_vwap = _square_revert_logf(
        spec, f0, n_bars, seed, symbol, phase_offset=off, apply_idio=False,
    )
    base = np.log(f0)
    d_imp = log_imp - base
    d_vwap = log_vwap - base
    pin = str(getattr(spec, "pin_relative_signs", "anti") or "anti")
    s_i = _first_jump_sign(log_imp)
    s_v = _first_jump_sign(log_vwap)
    flipped = False
    if pin == "anti" and s_i != 0.0 and s_v != 0.0 and s_i * s_v > 0.0:
        d_vwap = -d_vwap
        flipped = True
    elif pin == "aligned" and s_i != 0.0 and s_v != 0.0 and s_i * s_v < 0.0:
        d_vwap = -d_vwap
        flipped = True
    r_imp = d_imp[H:] - d_imp[:-H]
    r_vwap = d_vwap[H:] - d_vwap[:-H]
    v_imp = float(np.var(r_imp)) if len(r_imp) else 0.0
    v_vwap = float(np.var(r_vwap)) if len(r_vwap) else 0.0
    if v_imp < 1e-18 or v_vwap < 1e-18:
        raise ValueError(
            f"mixed_impulse_vwap degenerate component variance: v_imp={v_imp} v_vwap={v_vwap}"
        )
    # Relative shares of signal variance, preserving total Var ≈ clean impulse scale:
    #   Var(α r_imp) = share * v_imp,  Var(β r_vwap) = (1-share) * v_imp
    # ⇒ α = sqrt(share),  β = sqrt((1-share) * v_imp / v_vwap).
    alpha = float(np.sqrt(share))
    beta = float(np.sqrt((1.0 - share) * v_imp / v_vwap))
    return {
        "base": base,
        "d_imp": d_imp,
        "d_vwap": d_vwap,
        "alpha": alpha,
        "beta": beta,
        "r_imp_scaled": alpha * r_imp,
        "r_vwap_scaled": beta * r_vwap,
        "first_sign_imp": s_i,
        "first_sign_vwap_raw": s_v,
        "first_sign_vwap": -s_v if flipped else s_v,
        "flipped_vwap": float(flipped),
        "pin": pin,
    }


def _mixed_impulse_vwap_logf(
    spec: ScheduleSpec, f0: float, n_bars: int, seed: int, symbol: str,
) -> np.ndarray:
    """Combine pressure-block jumps (impulse) + phase-offset square flips (VWAP).

    Shares are of planted **signal variance** of H-bar log returns:
    ``Var(α r_imp) : Var(β r_vwap) = impulse_var_share : (1 - impulse_var_share)``.

    ``pin_relative_signs="anti"`` (default) flips the VWAP path when needed so the two
    jump trains start with opposite signs — the regime where close tracks fair.
    """
    parts = _mixed_component_paths(spec, f0, n_bars, seed, symbol)
    logf = float(parts["base"]) + float(parts["alpha"]) * parts["d_imp"] + float(parts["beta"]) * parts["d_vwap"]
    return _add_idio_brownian(logf, spec, seed, symbol)


def _draw(spec: ScheduleSpec, n_bars: int, seed: int, symbol: str) -> tuple[np.ndarray, np.ndarray]:
    """Per-bar log steps of F and their expectation (the drift, without the ``sigma_f`` shocks)."""
    if spec.family in ("momentum_persist", "pressure_blocks", "square_revert", "mixed_impulse_vwap"):
        raise ValueError(f"{spec.family} schedules are path-defined; use generate_schedule / schedule_drift")
    rng = np.random.default_rng(stable_seed("schedule", seed, symbol))
    sig = spec.sigma_f * float(np.exp(spec.sigma_dispersion * rng.standard_normal()))
    mu = spec.mu + spec.mu_std * float(rng.standard_normal())
    z = rng.standard_normal(n_bars - 1)
    if spec.family in ("random_walk", "ramp"):
        drift = np.full(n_bars - 1, mu)
    elif spec.family == "regime":
        mag = spec.regime_mu * float(np.exp(0.5 * rng.standard_normal()))
        flips = rng.random(n_bars - 1) < 1.0 / max(spec.regime_mean_bars, 1.0)
        sign0 = 1.0 if rng.random() < 0.5 else -1.0
        sign = sign0 * np.where(np.cumsum(flips) % 2 == 0, 1.0, -1.0)
        drift = mu + mag * sign
    else:  # pragma: no cover - guarded by pydantic Literal
        raise ValueError(spec.family)
    return drift + sig * z, drift


def _momentum_persist_logf(spec: ScheduleSpec, f0: float, n_bars: int, seed: int, symbol: str) -> np.ndarray:
    """Log-price path with exact H-bar momentum almost everywhere.

    Build two constant-drift halves with opposite signs (one flip near the midpoint).
    Inside each half, ``r(t, H) == r(t - H, H)`` exactly and per-bar moves stay small so
    resting cancels can track F. Only the ~2H bars whose windows straddle the seam break
    the identity (~1% of a 5-day path) — enough for always-long ≈ 0.5 on proxy (GRPO trains
    on proxy) while matching-window momentum stays ≥ 0.99.

    Mixing many opposite-sign overlapping phases under ``F[t+H] = F[t]^2 / F[t-H]`` makes
    adjacent-bar gaps grow linearly in time and blows up the book; a single mid-path flip
    avoids that.
    """
    H = int(spec.persist_bars)
    if H < 1:
        raise ValueError("persist_bars must be >= 1")
    if n_bars < 4 * H + 1:
        raise ValueError(f"n_bars={n_bars} too short for persist_bars={H} (need >= {4 * H + 1})")
    rng = np.random.default_rng(stable_seed("schedule", seed, symbol))
    sig = spec.sigma_f * float(np.exp(spec.sigma_dispersion * rng.standard_normal()))
    mu = spec.mu + spec.mu_std * float(rng.standard_normal())
    ret_scale = max(abs(sig) * np.sqrt(H), 5e-3)
    sign0 = 1.0 if rng.random() < 0.5 else -1.0
    # Flip on an H boundary near the midpoint so each half has room for a full free+copy seed.
    mid = max(2 * H, min(n_bars - 2 * H, (n_bars // (2 * H)) * H))
    logf = np.empty(n_bars, dtype=float)
    logf[0] = np.log(f0)

    def _fill_constant_drift(start: int, end: int, sign: float) -> None:
        """Fill logf[start+1:end] with per-bar step ``sign*ret_scale/H + mu`` (logf[start] must be set)."""
        step = sign * ret_scale / H + mu
        for t in range(start + 1, end):
            logf[t] = logf[t - 1] + step

    logf[0] = np.log(f0)
    _fill_constant_drift(0, mid + 1, sign0)          # bars [0, mid]
    _fill_constant_drift(mid, n_bars, -sign0)         # bars (mid, n_bars); seam continuous
    return logf


def generate_schedule(spec: ScheduleSpec, f0: float, n_bars: int, seed: int, symbol: str) -> np.ndarray:
    """Target path of length ``n_bars`` (dollars) with ``F[0] == f0``."""
    if spec.family == "momentum_persist":
        logf = _add_idio_brownian(
            _momentum_persist_logf(spec, f0, n_bars, seed, symbol), spec, seed, symbol,
        )
        return np.exp(logf)
    if spec.family == "pressure_blocks":
        logf, _ = _pressure_blocks_logf_and_sign(spec, f0, n_bars, seed, symbol)
        return np.exp(_add_idio_brownian(logf, spec, seed, symbol))
    if spec.family == "square_revert":
        return np.exp(_square_revert_logf(spec, f0, n_bars, seed, symbol))
    if spec.family == "mixed_impulse_vwap":
        return np.exp(_mixed_impulse_vwap_logf(spec, f0, n_bars, seed, symbol))
    steps, _ = _draw(spec, n_bars, seed, symbol)
    logf = np.log(f0) + np.concatenate([[0.0], np.cumsum(steps)])
    return np.exp(_add_idio_brownian(logf, spec, seed, symbol))


def schedule_drift(spec: ScheduleSpec, n_bars: int, seed: int, symbol: str) -> np.ndarray:
    """Expected log step of F from bar ``i`` to ``i + 1`` (length ``n_bars``; the last entry repeats)."""
    if spec.family == "momentum_persist":
        logf = _momentum_persist_logf(spec, 1.0, n_bars, seed, symbol)
        steps = np.diff(logf)
        return np.append(steps, steps[-1])
    if spec.family == "pressure_blocks":
        logf, _ = _pressure_blocks_logf_and_sign(spec, 1.0, n_bars, seed, symbol)
        steps = np.diff(logf)
        return np.append(steps, steps[-1])
    if spec.family == "square_revert":
        # Drift ignores idio shocks (zero-mean); use noiseless square path.
        logf = _square_revert_logf(spec, 1.0, n_bars, seed, symbol, apply_idio=False)
        steps = np.diff(logf)
        return np.append(steps, steps[-1])
    if spec.family == "mixed_impulse_vwap":
        # Drift = planted components only (idio mean zero).
        quiet = ScheduleSpec.model_validate({
            **spec.model_dump(), "idio_sigma": 0.0,
        })
        logf = _mixed_impulse_vwap_logf(quiet, 1.0, n_bars, seed, symbol)
        steps = np.diff(logf)
        return np.append(steps, steps[-1])
    _, drift = _draw(spec, n_bars, seed, symbol)
    return np.append(drift, drift[-1])


def initial_prices(symbols: list[str], seed: int, lo: float, hi: float) -> dict[str, float]:
    out = {}
    for s in symbols:
        rng = np.random.default_rng(stable_seed("price", seed, s))
        out[s] = round(float(np.exp(rng.uniform(np.log(lo), np.log(hi)))), 2)
    return out
