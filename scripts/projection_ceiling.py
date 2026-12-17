"""Projection ceiling M_max: best overlap of an elliptically polarized signal with an injection.

The wavelet model writes the detector response as

    h_I(f) = c_I e^{-2 pi i f dt_I} H(f),   c_I = F+_I(a, d, psi) + i eps Fx_I(a, d, psi),

with a single spectrum H shared by all detectors. Letting H be *any* complex
spectrum (unlimited wavelets, no noise), the best H at each frequency is the
least-squares projection of the whitened data 2-vector onto the model direction
a(f) = (c_I e^{-2 pi i f dt_I} / sqrt(S_I))_I, so

    M(a, d, psi, eps)^2 = sum_f |a^dag s|^2 / |a|^2  /  sum_f |s|^2   (whitened s)

and M_max = max over (alpha, delta, psi, eps). Only the ratio c_L / c_H and the
relative delay dt_L - dt_H matter, so M depends on the sky only through those.

The search is a Fibonacci sky grid x psi grid x eps grid, followed by Nelder-Mead
refinement from the best grid points. ``1 - M_max^2`` is the fraction of the
squared network SNR the elliptical model cannot reach; ``1 - M_max`` is the
overlap loss it forces.

Input is a run ``.npz`` of ``wavelet_reconstruction.py``: ``true_signal`` (the
noise-free injected detector strains on the analysis band) and ``freqs``. The PSD
is rebuilt with the analytic design PSD exactly as the run's likelihood uses it.
M is scale-invariant, so any amplitude of a sweep gives the same value.

Usage::

    python scripts/projection_ceiling.py RUN.npz [--gap 0.055]
"""

from __future__ import annotations

import argparse

import numpy as np
from scipy.optimize import minimize

from hyperwave.detectors.geometry import get_detector
from hyperwave.detectors.lvk import DetectorNoise, GW

TRIGGER = 1268189526.951953
DETECTORS = ["H1", "L1"]
RA_INJ, DEC_INJ = 1.375, -0.2108


def design_psd(duration, fs, fmin, fmax):
    """(n_ifo, n_freq_masked) PSD, built as in wavelet_reconstruction.build_problem."""
    noise = DetectorNoise(duration, fs, TRIGGER, DETECTORS,
                          minimum_frequency=fmin, maximum_frequency=fmax)
    noise.generate_noise(real_noise=False, seed=0)
    inj = GW(noise, approximant="SineGaussian", reference_frequency=50.0,
             parameters=["quality", "frequency", "hrss", "phase", "eccentricity", "shifts",
                         "psi", "ra", "dec"],
             static_parameters={"geocent_time": TRIGGER}, waveform_backend="ml4gw")
    f, asd0 = inj.detector_asd_masked(0)
    return f, np.array([asd0, inj.detector_asd_masked(1)[1]]) ** 2


class Ceiling:
    def __init__(self, signal, psd, freqs):
        self.s = np.asarray(signal)                      # (2, nf)
        self.S = np.asarray(psd, dtype=float)
        self.w = 2 * np.pi * np.asarray(freqs)
        self.norm = np.sum(np.abs(self.s) ** 2 / self.S)  # <s|s> up to 4 df
        self.A = self.s[0] / self.S[0]                   # c_H^* coefficient
        self.dets = [get_detector(d) for d in DETECTORS]

    def geometry(self, ra, dec, psi):
        """F+, Fx per detector (2, ...) and relative delay dt_L - dt_H (...)."""
        fp, fc = zip(*(d.antenna_response(ra, dec, psi, TRIGGER) for d in self.dets))
        dt = [d.time_delay_from_geocenter(ra, dec, TRIGGER) for d in self.dets]
        return np.array(fp), np.array(fc), dt[1] - dt[0]

    def m2_grid(self, fp, fc, tau, eps):
        """M^2 for one sky point: fp, fc (2, n_psi); eps (n_eps,) -> (n_psi, n_eps)."""
        B = np.exp(1j * self.w * tau) * self.s[1] / self.S[1]      # c_L^* coefficient
        P, Q, R = np.abs(self.A) ** 2, np.abs(B) ** 2, np.conj(self.A) * B
        cH = fp[0][:, None] + 1j * eps[None, :] * fc[0][:, None]   # (n_psi, n_eps)
        cL = fp[1][:, None] + 1j * eps[None, :] * fc[1][:, None]
        aH, aL = np.abs(cH) ** 2, np.abs(cL) ** 2
        cross = (cH * np.conj(cL))[..., None]                       # multiplies conj(A) B
        num = aH[..., None] * P + aL[..., None] * Q + 2 * np.real(cross * R)
        den = aH[..., None] / self.S[0] + aL[..., None] / self.S[1]
        return np.sum(num / den, axis=-1) / self.norm

    def m(self, x):
        ra, dec, psi, eps = x
        fp, fc, tau = self.geometry(ra, dec, psi)
        return float(np.sqrt(self.m2_grid(fp, fc, tau[0], np.array([eps]))[0, 0]))


def fibonacci_sky(n):
    i = np.arange(n) + 0.5
    dec = np.arcsin(1 - 2 * i / n)
    ra = np.mod(np.pi * (1 + 5**0.5) * i, 2 * np.pi)
    return ra, dec


def search(c, n_sky, n_psi, n_eps, n_refine=8, fixed_sky=None):
    psi = np.linspace(0, np.pi, n_psi, endpoint=False)
    eps = np.linspace(-1, 1, n_eps)
    ras, decs = (np.array([fixed_sky[0]]), np.array([fixed_sky[1]])) if fixed_sky \
        else fibonacci_sky(n_sky)
    best = []
    for ra, dec in zip(ras, decs):
        fp, fc, tau = c.geometry(ra, dec, psi)
        m2 = c.m2_grid(fp, fc, tau[0], eps)
        k = np.unravel_index(np.argmax(m2), m2.shape)
        best.append((m2[k], ra, dec, psi[k[0]], eps[k[1]]))
    best.sort(key=lambda b: -b[0])

    out = None
    for _, ra, dec, ps, ep in best[:n_refine]:
        if fixed_sky:
            f = lambda x: -c.m((ra, dec, x[0], np.clip(x[1], -1, 1)))
            r = minimize(f, [ps, ep], method="Nelder-Mead",
                         options=dict(xatol=1e-6, fatol=1e-10, maxiter=4000))
            x = (ra, dec, r.x[0], float(np.clip(r.x[1], -1, 1)))
        else:
            f = lambda x: -c.m((x[0], np.clip(x[1], -np.pi / 2, np.pi / 2), x[2],
                                np.clip(x[3], -1, 1)))
            r = minimize(f, [ra, dec, ps, ep], method="Nelder-Mead",
                         options=dict(xatol=1e-6, fatol=1e-10, maxiter=8000))
            x = (r.x[0] % (2 * np.pi), float(np.clip(r.x[1], -np.pi / 2, np.pi / 2)),
                 r.x[2], float(np.clip(r.x[3], -1, 1)))
        val = c.m(x)
        if out is None or val > out[0]:
            out = (val, x)
    return out, np.sqrt(best[0][0])


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("npz", nargs="+", help="run .npz file(s) with true_signal and freqs")
    p.add_argument("--duration", type=float, default=4.0)
    p.add_argument("--fs", type=float, default=2048.0)
    p.add_argument("--fmin", type=float, default=20.0)
    p.add_argument("--fmax", type=float, default=1000.0)
    p.add_argument("--n-sky", type=int, default=6000)
    p.add_argument("--n-psi", type=int, default=36)
    p.add_argument("--n-eps", type=int, default=41)
    p.add_argument("--gap", type=float, default=None,
                   help="observed overlap gap to split (e.g. 0.055 at rho = 30)")
    args = p.parse_args()

    f, psd = design_psd(args.duration, args.fs, args.fmin, args.fmax)
    for path in args.npz:
        z = np.load(path, allow_pickle=True)
        freqs = np.asarray(z["freqs"])
        if freqs.shape != f.shape or not np.allclose(freqs, f):
            raise SystemExit(f"{path}: frequency grid does not match the rebuilt PSD")
        c = Ceiling(z["true_signal"], psd, freqs)

        (m_inj, x_inj), _ = search(c, 0, args.n_psi, args.n_eps,
                                   fixed_sky=(RA_INJ, DEC_INJ))
        (m_max, x), m_grid = search(c, args.n_sky, args.n_psi, args.n_eps)
        if m_inj > m_max:                     # the injected sky is a valid candidate
            m_max, x = m_inj, x_inj

        print(f"\n{path}")
        print(f"  waveform={z['waveform']}  polarized={bool(z['polarized'])}  "
              f"rho_inj={float(z['inj_snr']):.1f}")
        print(f"  at the injected sky, max over (psi, eps): M = {m_inj:.4f} "
              f"(psi={x_inj[2] % np.pi:.3f}, eps={x_inj[3]:+.3f})")
        print(f"  whole sky: grid {m_grid:.4f}, refined M_max = {m_max:.4f} at "
              f"ra={x[0]:.3f} dec={x[1]:.3f} psi={x[2] % np.pi:.3f} eps={x[3]:+.3f}")
        print(f"  1 - M_max^2 = {1 - m_max**2:.4f}   1 - M_max = {1 - m_max:.4f}")
        if args.gap is not None:
            print(f"  of the gap {args.gap:.3f}: projection {1 - m_max:.4f} "
                  f"({(1 - m_max) / args.gap:.0%}), remainder {args.gap - (1 - m_max):.4f}")


if __name__ == "__main__":
    main()
