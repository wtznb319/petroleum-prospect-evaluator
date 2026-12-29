"""1D synthetic seismic wedge modeling and Widess thin-bed tuning thickness analysis."""

from __future__ import annotations

import numpy as np


def ricker_wavelet(
    f0_hz: float = 30.0,
    dt_s: float = 0.001,
    duration_s: float = 0.128,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a zero-phase Ricker wavelet sampled at ``dt_s``."""
    half = duration_s / 2.0
    t = np.arange(-half, half + dt_s / 2.0, dt_s)
    pft = np.pi * f0_hz * t
    w = (1.0 - 2.0 * (pft ** 2)) * np.exp(-(pft ** 2))
    return t, w


def simulate_wedge_tuning(
    vp_shale: float = 2650.0,
    rho_shale: float = 2.38,
    vp_sand: float = 2300.0,
    rho_sand: float = 2.12,
    f0_hz: float = 32.0,
    max_thick_m: float = 65.0,
    n_traces: int = 131,
    dt_s: float = 0.0005,
) -> dict:
    """Build a 2D shale-sand-shale wedge model and compute Widess tuning curve."""
    z_shale = float(vp_shale * rho_shale)
    z_sand = float(vp_sand * rho_sand)
    r_top = (z_sand - z_shale) / (z_sand + z_shale)
    r_base = -r_top

    wavelength_m = float(vp_sand / f0_hz)
    tuning_m = wavelength_m / 4.0

    thicknesses = np.linspace(0.0, max_thick_m, n_traces)
    t_wave, wave = ricker_wavelet(f0_hz=f0_hz, dt_s=dt_s, duration_s=0.140)

    # Time window covering top + max sand twt + padding
    twt_max_s = 2.0 * max_thick_m / vp_sand
    t_total = twt_max_s + 0.12
    t_axis = np.arange(0.0, t_total, dt_s)
    t0_s = 0.05

    ai_section = np.full((len(t_axis), n_traces), z_shale, dtype=float)
    seis_section = np.zeros((len(t_axis), n_traces), dtype=float)
    peak_amp = np.zeros(n_traces, dtype=float)
    apparent_twt_ms = np.zeros(n_traces, dtype=float)
    true_twt_ms = (2.0 * thicknesses / vp_sand) * 1000.0

    for j, h_m in enumerate(thicknesses):
        twt_s = 2.0 * h_m / vp_sand
        t_bot_s = t0_s + twt_s
        # Populate acoustic impedance wedge
        sand_mask = (t_axis >= t0_s) & (t_axis <= t_bot_s)
        ai_section[sand_mask, j] = z_sand

        # Sub-sample interpolated reflectivity spikes for smooth tuning curves
        refl = np.zeros_like(t_axis)
        i_top = t0_s / dt_s
        it0 = int(np.floor(i_top))
        f_top = i_top - it0
        if 0 <= it0 < len(refl) - 1:
            refl[it0] += r_top * (1.0 - f_top)
            refl[it0 + 1] += r_top * f_top

        i_bot = t_bot_s / dt_s
        ib0 = int(np.floor(i_bot))
        f_bot = i_bot - ib0
        if 0 <= ib0 < len(refl) - 1:
            refl[ib0] += r_base * (1.0 - f_bot)
            refl[ib0 + 1] += r_base * f_bot

        trace = np.convolve(refl, wave, mode="same")
        seis_section[:, j] = trace

        # Composite amplitude & apparent peak-to-trough time separation
        if h_m < 1e-6:
            peak_amp[j] = 0.0
            apparent_twt_ms[j] = 0.0
        else:
            peak_amp[j] = float(np.max(np.abs(trace)))
            idx_max = int(np.argmax(trace))
            idx_min = int(np.argmin(trace))
            apparent_twt_ms[j] = abs(t_axis[idx_max] - t_axis[idx_min]) * 1000.0

    # Wavelet amplitude spectrum
    n_fft = 1024
    freq_hz = np.fft.rfftfreq(n_fft, d=dt_s)
    amp_spec = np.abs(np.fft.rfft(wave, n=n_fft))
    amp_spec /= max(float(amp_spec.max()), 1e-9)

    return {
        "z_shale": z_shale,
        "z_sand": z_sand,
        "r_top": r_top,
        "r_base": r_base,
        "f0_hz": f0_hz,
        "wavelength_m": wavelength_m,
        "tuning_m": tuning_m,
        "thicknesses": thicknesses,
        "t_ms": t_axis * 1000.0,
        "t0_ms": t0_s * 1000.0,
        "ai_section": ai_section,
        "seis_section": seis_section,
        "peak_amp": peak_amp,
        "apparent_twt_ms": apparent_twt_ms,
        "true_twt_ms": true_twt_ms,
        "t_wave_ms": t_wave * 1000.0,
        "wavelet": wave,
        "freq_hz": freq_hz,
        "amp_spec": amp_spec,
        "resolved_amp": abs(r_top),
    }
