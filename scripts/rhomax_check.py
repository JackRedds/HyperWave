"""rho_max check (Report M5). Smallest single-component pre-projection SNR that fits an injection, over the whole sky.

For each (sky, psi, eps): M = free-spectrum overlap (projection_ceiling.Ceiling), and the
component amplitude in 'snr' units (network reference PSD, unit response) needed to carry
the projected signal is rho_inj * M / g, g^2 = sum_I |c_I|^2 S_ref(f0) / S_I(f0).
Keep points whose overlap loss costs Delta lnL = rho^2 (1 - M) <= dlnl.
Overlapping components add coherently, so a cap rho_max forces D >= amp / rho_max.

Usage: python scripts/rhomax_check.py RUN.npz F0_HZ [DLNL=2] [N_SKY=4000]
(F0 only selects the PSD bin for the H1/L1 weights; the design PSDs are equal, so
any value works.)
"""
import sys
import numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import projection_ceiling as pc

npz, f0 = sys.argv[1], float(sys.argv[2])
dlnl = float(sys.argv[3]) if len(sys.argv) > 3 else 2.0
z = np.load(npz)
f, psd = pc.design_psd(4.0, 2048.0, 20.0, 1000.0)
c = pc.Ceiling(z["true_signal"], psd, z["freqs"])
k = np.argmin(np.abs(f - f0))
w = (1.0 / psd[:, k]) / np.sum(1.0 / psd[:, k])           # S_ref(f0)/S_I(f0)
rho = float(z["inj_snr"])

def scan(ras, decs, psis, epss):
    out = []
    for ra, dec in zip(ras, decs):
        fp, fc, tau = c.geometry(ra, dec, psis)
        M = np.sqrt(np.clip(c.m2_grid(fp, fc, tau[0], epss), 0, None))       # (npsi, neps)
        cH = fp[0][:, None] + 1j * epss[None] * fc[0][:, None]
        cL = fp[1][:, None] + 1j * epss[None] * fc[1][:, None]
        g = np.sqrt(w[0] * np.abs(cH) ** 2 + w[1] * np.abs(cL) ** 2)
        out.append((M, g, ra, dec))
    return out

psis = np.linspace(0, np.pi, 36, endpoint=False); epss = np.linspace(-1, 1, 41)
# validation at the injected sky
(M, g, _, _), = scan([pc.RA_INJ], [pc.DEC_INJ], psis, epss)
ok = M >= M.max() - 1e-3
print(f"{npz.split('/')[-3]} rho={rho:.0f}: injected sky, M_max={M.max():.5f}, "
      f"min amp among near-best = {np.min(rho * M[ok] / g[ok]):.1f}")
ras, decs = pc.fibonacci_sky(int(sys.argv[4]) if len(sys.argv) > 4 else 4000)
best = (np.inf, None)
for M, g, ra, dec in scan(ras, decs, psis, epss):
    ok = rho**2 * (1 - M) <= dlnl
    if ok.any():
        a = np.min(rho * M[ok] / g[ok])
        if a < best[0]: best = (a, (ra, dec, M[ok].max()))
print(f"   whole sky, Delta lnL <= {dlnl}: min amp = {best[0]:.1f}"
      + (f" at ra={best[1][0]:.2f} dec={best[1][1]:.2f} (M={best[1][2]:.5f})" if best[1] else ""))
