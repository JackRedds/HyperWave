"""Time-frequency occupancy A of the injected burst families (paper Sec. diagnostics).

For each family the *pure* projected injection (no detector noise) is generated
through the same ``GW`` / ml4gw path ``wavelet_reconstruction.py`` uses, whitened
and tiled with a sine-window short-time Fourier transform at every dyadic window
length n in {2^2, ..., 2^12}. ``N_n`` is the smallest number of pixels holding a
fraction ``eta`` of the network energy; the occupancy is

    A = min_n N_n * dtau_n * dnu_n = (1/2) min_n N_n.

Transform conventions (all fixed here, reported in the output):

* whitening: h_bar(f) = h(f) / ASD(f) with the analytic design ASD the likelihood
  uses, on the analysis band [fmin, fmax] only (zero outside, as in the likelihood);
  the time series is the inverse real FFT over the full T * fs segment.
* window: w_n[j] = sin(pi (j + 1/2) / n), hop n/2. sum_k w_n^2[j - k n/2] = 1, so the
  frames form a tight frame and the pixel energies sum to sum_j h_bar[j]^2.
* padding: none. The segment is treated as periodic (it is the inverse FFT of a
  frequency-domain signal), frames wrap circularly, and n divides T * fs, so there
  are exactly 2 T fs / n frames and no edge loss.
* spectrum: one-sided. Bins m = 0..n/2 of each frame; interior bins carry
  2|X|^2 (the m and n-m bins of a real signal), DC and Nyquist |X|^2. Each pixel
  spans dtau = n / (2 fs) by dnu = fs / n (area 1/2), and the T * fs pixels tile
  [0, T] x [0, fs/2].
* normalization: E_km = (c/n) * sum_I |X_I[k, m]|^2 (one-sided weights as above), with c
  chosen so sum_km E_km = rho^2 = sum_I 4 df sum_f |h_I|^2 / S_I. A depends only
  on energy fractions, so c does not affect it.

The white noise burst is a random waveform: ``--wnb-seeds`` evaluates it over
several torch seeds (seed 0 is the one ``wavelet_reconstruction.py --seed 0``
injects) and reports the spread.

Usage::

    python scripts/occupancy_table.py                       # table to stdout
    python scripts/occupancy_table.py --csv occ.csv --latex occ.tex --wnb-seeds 0-19
"""

from __future__ import annotations

import argparse
import csv

import numpy as np
import torch

from hyperwave.detectors.lvk import DetectorNoise, GW
from hyperwave.detectors.waveforms import network_optimal_snr

RA, DEC, PSI = 1.375, -0.2108, 1.1
TRIGGER = 1268189526.951953
DETECTORS = ["H1", "L1"]

# The paper's injections (Sec. waveforms). Amplitudes are irrelevant to A.
FAMILIES = {
    "sg": dict(
        label="Sine-Gaussian", approximant="SineGaussian",
        parameters=["quality", "frequency", "hrss", "phase", "eccentricity", "shifts",
                    "psi", "ra", "dec"],
        values=dict(quality=20.0, frequency=100.0, hrss=4.2e-22, phase=0.0,
                    eccentricity=0.0, shifts=0.0)),
    "gaussian": dict(
        label="Gaussian pulse", approximant="Gaussian",
        parameters=["hrss", "polarization", "eccentricity", "duration", "psi", "ra", "dec"],
        values=dict(hrss=7.7e-19, polarization=0.0, eccentricity=0.0, duration=1.0e-3)),
    "cs": dict(
        label="Cosmic-string cusp", approximant="CosmicString",
        parameters=["power", "amplitude", "f_high", "psi", "ra", "dec"],
        values=dict(power=-4.0 / 3.0, amplitude=6.0e-21, f_high=1000.0)),
    "wnb": dict(
        label="White-noise burst", approximant="WhiteNoiseBurst",
        parameters=["frequency", "bandwidth", "eccentricity", "phase", "int_hdot_squared",
                    "psi", "ra", "dec", "duration"],
        values=dict(frequency=300.0, bandwidth=100.0, eccentricity=0.0, phase=0.0,
                    int_hdot_squared=1.7e-37, duration=0.05)),
}


def whitened_signal(fam, duration, fs, fmin, fmax, torch_seed=0):
    """Whitened network time series (n_ifo, T*fs) of the pure injection, and rho."""
    noise = DetectorNoise(duration, fs, TRIGGER, DETECTORS,
                          minimum_frequency=fmin, maximum_frequency=fmax)
    noise.generate_noise(real_noise=False, seed=0)  # only the PSD is used
    spec = FAMILIES[fam]
    inj = GW(noise, approximant=spec["approximant"], reference_frequency=50.0,
             parameters=spec["parameters"], static_parameters={"geocent_time": TRIGGER},
             waveform_backend="ml4gw")
    vals = dict(spec["values"], psi=PSI, ra=RA, dec=DEC)
    theta = np.array([[vals[k] for k in spec["parameters"]]])
    torch.manual_seed(torch_seed)
    sig = inj.make_injections_to_ifo_batch(theta)[0]           # (n_ifo, n_masked)
    f, asd0 = inj.detector_asd_masked(0)
    asd = np.array([asd0, inj.detector_asd_masked(1)[1]])
    rho = network_optimal_snr(sig, asd**2, f[1] - f[0])

    f_full = inj.frequency_array_unmasked()
    n_t = int(round(duration * fs))
    assert f_full.size == n_t // 2 + 1
    mask = (f_full >= fmin) & (f_full <= fmax)
    assert mask.sum() == f.size
    full = np.zeros((len(DETECTORS), f_full.size), dtype=complex)
    full[:, mask] = sig / asd
    return np.fft.irfft(full, n=n_t, axis=-1), rho


def pixel_energies(x, n):
    """One-sided sine-window STFT energies, hop n/2, circular framing.

    ``x`` is (n_ifo, N); returns the network energies (n_frames * (n/2+1),) summing
    to sum(x**2).
    """
    n_ifo, N = x.shape
    hop = n // 2
    assert N % hop == 0
    w = np.sin(np.pi * (np.arange(n) + 0.5) / n)
    starts = np.arange(0, N, hop)
    idx = (starts[:, None] + np.arange(n)[None, :]) % N         # (frames, n)
    X = np.fft.rfft(x[:, idx] * w, axis=-1)                     # (ifo, frames, n/2+1)
    P = np.abs(X) ** 2
    P[..., 1:-1] *= 2.0                                         # one-sided weights
    E = P.sum(axis=0) / n
    return E.ravel()


def occupancy(x, fs, eta=0.9, powers=range(2, 13)):
    """Per-resolution counts N_n and the occupancy A = min_n N_n / 2."""
    total = np.sum(x**2)
    rows = []
    for p in powers:
        n = 2**p
        E = pixel_energies(x, n)
        assert np.isclose(E.sum(), total, rtol=1e-9), "frame is not tight"
        c = np.cumsum(np.sort(E)[::-1]) / total
        N_n = int(np.searchsorted(c, eta) + 1)
        rows.append(dict(n=n, dtau=n / (2 * fs), dnu=fs / n, N_n=N_n, area=N_n / 2))
    best = min(r["N_n"] for r in rows)
    return best / 2, [r["n"] for r in rows if r["N_n"] == best], rows


class OccupancyCurve:
    """N_n(eta) for every resolution, from one set of pixel energies.

    ``area(eta)`` = (1/2) min_n N_n(eta). The resolvable occupancy at network SNR
    ``rho`` leaves out a remainder carrying SNR ``rho_star`` at every amplitude,
    eta(rho) = 1 - rho_star^2 / rho^2, so ``area_res(rho, rho_star)`` counts the
    cells needed until what is left could not support another component.
    """

    def __init__(self, x, powers=range(2, 13)):
        total = np.sum(x**2)
        self.cum = [np.cumsum(np.sort(pixel_energies(x, 2**p))[::-1]) / total
                    for p in powers]

    def counts(self, eta):
        return np.array([int(np.searchsorted(c, eta) + 1) for c in self.cum])

    def area(self, eta):
        return self.counts(eta).min() / 2

    def area_res(self, rho, rho_star):
        eta = 1.0 - (rho_star / np.asarray(rho, dtype=float)) ** 2
        return np.array([self.area(e) for e in np.atleast_1d(eta)])


def parse_seeds(spec):
    out = []
    for part in spec.split(","):
        lo, sep, hi = part.partition("-")
        out += list(range(int(lo), int(hi) + 1)) if sep else [int(lo)]
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--duration", type=float, default=4.0)
    p.add_argument("--fs", type=float, default=2048.0)
    p.add_argument("--fmin", type=float, default=20.0)
    p.add_argument("--fmax", type=float, default=1000.0)
    p.add_argument("--eta", type=float, default=0.9)
    p.add_argument("--wnb-seeds", default="0", help="torch seeds for the wnb, e.g. 0-19")
    p.add_argument("--csv", default=None, help="write per-resolution N_n for every family")
    p.add_argument("--latex", default=None, help="write the summary table as LaTeX")
    args = p.parse_args()

    summary, per_n = [], []
    for fam in FAMILIES:
        seeds = parse_seeds(args.wnb_seeds) if fam == "wnb" else [0]
        res = []
        for s in seeds:
            x, rho = whitened_signal(fam, args.duration, args.fs, args.fmin, args.fmax, s)
            A, nbest, rows = occupancy(x, args.fs, args.eta)
            res.append((s, A, nbest))
            for r in rows:
                per_n.append(dict(family=fam, seed=s, **r))
        A0, n0 = res[0][1], res[0][2]
        As = np.array([r[1] for r in res])
        summary.append(dict(family=fam, label=FAMILIES[fam]["label"], A=A0, n=n0,
                            dtau=[n / (2 * args.fs) for n in n0],
                            dnu=[args.fs / n for n in n0],
                            A_min=As.min(), A_med=float(np.median(As)), A_max=As.max(),
                            n_all=sorted({n for r in res for n in r[2]}), nseeds=len(res)))

    print(f"eta={args.eta}  T={args.duration}s  fs={args.fs}Hz  band={args.fmin}-{args.fmax}Hz")
    print(f"{'family':>8s} {'A':>6s} {'n*':>10s} {'dtau* [ms]':>12s} {'dnu* [Hz]':>10s}  seeds")
    for r in summary:
        extra = (f"  A over {r['nseeds']} seeds: {r['A_min']:g}-{r['A_max']:g} "
                 f"(median {r['A_med']:g}); n* in {r['n_all']}") if r["nseeds"] > 1 else ""
        print(f"{r['family']:>8s} {r['A']:6.1f} {'/'.join(map(str, r['n'])):>10s} "
              f"{'/'.join(f'{d*1e3:g}' for d in r['dtau']):>12s} "
              f"{'/'.join(f'{d:g}' for d in r['dnu']):>10s}{extra}")
    print("\nN_n by resolution (seed 0):")
    ns = sorted({r["n"] for r in per_n})
    print(f"{'family':>8s} " + " ".join(f"{n:>6d}" for n in ns))
    for fam in FAMILIES:
        s0 = parse_seeds(args.wnb_seeds)[0] if fam == "wnb" else 0
        Ns = {r["n"]: r["N_n"] for r in per_n if r["family"] == fam and r["seed"] == s0}
        print(f"{fam:>8s} " + " ".join(f"{Ns[n]:>6d}" for n in ns))

    if args.csv:
        with open(args.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(per_n[0]))
            w.writeheader()
            w.writerows(per_n)
    if args.latex:
        with open(args.latex, "w") as fh:
            fh.write("\\begin{tabular}{lrrrr}\n\\toprule\n"
                     "Family & $\\mathcal{A}$ & $n^\\ast$ & $\\Delta\\tau_{n^\\ast}$ [ms]"
                     " & $\\Delta\\nu_{n^\\ast}$ [Hz] \\\\\n\\midrule\n")
            for r in summary:
                fh.write(f"{r['label']} & {r['A']:g} & {', '.join(map(str, r['n']))} & "
                         f"{', '.join(f'{d*1e3:g}' for d in r['dtau'])} & "
                         f"{', '.join(f'{d:g}' for d in r['dnu'])} \\\\\n")
            fh.write("\\bottomrule\n\\end{tabular}\n")


if __name__ == "__main__":
    main()
