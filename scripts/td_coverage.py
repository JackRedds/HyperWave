"""Pointwise coverage of the time-domain 90% credible band (paper Fig. timedomain).

For each run ``.npz`` (``inj_t``, ``band_lo_t``, ``band_hi_t``, ``t``: whitened
time series per detector, as ``wavelet_reconstruction.py`` saves them) this
reports, over the window ``|t - t_peak| <= --window`` (t_peak = peak of the
network whitened power, as plotted):

* ``frac``: fraction of samples where the injection lies inside the band;
* ``E-frac``: the same, weighted by the squared whitened injection (the fraction of
  the injected SNR^2 that falls inside the band), which discounts the tails
  where signal and band are both ~0;
* ``max miss``: the largest distance from the injection to the band, as a fraction
  of the peak |injection| in that detector.

Samples are strongly correlated and all come from one noise realization, so
these are descriptive, not a calibration test of the band.

Usage::

    python scripts/td_coverage.py RUN.npz [RUN.npz ...] [--window 0.06]
"""

from __future__ import annotations

import argparse

import numpy as np


def coverage(z, window):
    t, s = z["t"], z["inj_t"]
    lo, hi = z["band_lo_t"], z["band_hi_t"]
    tp = t[np.argmax(np.sum(s**2, axis=0))]
    w = np.abs(t - tp) <= window
    rows = []
    for i in range(s.shape[0]):
        si, inside = s[i, w], (s[i, w] >= lo[i, w]) & (s[i, w] <= hi[i, w])
        miss = np.maximum(0.0, np.maximum(lo[i, w] - si, si - hi[i, w]))
        rows.append(dict(frac=inside.mean(), efrac=(si**2 * inside).sum() / (si**2).sum(),
                         maxmiss=miss.max() / np.abs(si).max(), n=int(w.sum())))
    sw, inside = s[:, w], (s[:, w] >= lo[:, w]) & (s[:, w] <= hi[:, w])
    net = dict(frac=inside.mean(), efrac=(sw**2 * inside).sum() / (sw**2).sum())
    return rows, net


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("npz", nargs="+")
    p.add_argument("--window", type=float, default=0.06, help="half-width in seconds")
    args = p.parse_args()
    print(f"{'run':>40s} {'ifo':>3s} {'frac':>6s} {'E-frac':>7s} {'max miss':>9s}")
    for path in args.npz:
        z = np.load(path, allow_pickle=True)
        rows, net = coverage(z, args.window)
        name = f"{z['waveform']} rho={float(z['inj_snr']):.0f}"
        for ifo, r in zip(("H1", "L1"), rows):
            print(f"{name:>40s} {ifo:>3s} {r['frac']:6.3f} {r['efrac']:7.3f} {r['maxmiss']:9.1%}")
        print(f"{name:>40s} {'net':>3s} {net['frac']:6.3f} {net['efrac']:7.3f}")


if __name__ == "__main__":
    main()
