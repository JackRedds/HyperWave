"""Injected waveform families shared by the wavelet-reconstruction scripts.

Only NumPy is imported at module level (bilby is imported lazily by the prior
builders), so lightweight drivers such as ``wavelet_param_sweep.py --dry-run`` can
use the registry without pulling in eryn/torch.

Each ``FAMILIES`` entry gives:

* ``approximant`` / ``waveform_backend``: what the ``GW`` injector generates
  (backend ``None`` = GW's default, LAL);
* ``parameters``: the parameter order the injector expects;
* ``defaults``: the single hand-picked injection of ``wavelet_reconstruction.py``
  (sky excluded; see ``DEFAULT_SKY``);
* ``prior``: the default campaign prior (``wavelet_injection_campaign.py``);
* ``amplitude`` / ``snr_power``: the parameter an injected-SNR target rescales,
  with the network SNR scaling as ``amplitude**snr_power``;
* ``ellipticity``: the polarisation ellipticity used on the ``--fixed-sky`` path.
"""

from __future__ import annotations

import numpy as np

DETECTORS = ["H1", "L1"]
TRIGGER_TIME = 1268189526.951953
DEFAULT_SKY = dict(ra=1.375, dec=-0.2108, psi=1.1)

# default BBH component masses [Msun]; used when only one of mass_1/mass_2 is overridden
BBH_M1, BBH_M2 = 36.0, 29.0


def chirp_mass_ratio(m1, m2):
    m1, m2 = max(m1, m2), min(m1, m2)
    return (m1 * m2) ** 0.6 / (m1 + m2) ** 0.2, m2 / m1


def cbc_ellipticity(params):
    # CBC cross-polarisation convention (lalsimulation): h_cross = -eps * i * h_plus,
    # with eps = 2 cos(iota) / (1 + cos^2 iota). The sign matters for the fixed-sky
    # path; when the sky is sampled, ellipticity is free over [-1, 1].
    c = params["cos_theta_jn"]
    return -2.0 * c / (1.0 + c**2)


def _linear(params):
    return 0.0


# ---------------------------------------------------------------- campaign priors
def _sky_priors():
    from bilby.core.prior import Cosine, Uniform
    return dict(ra=Uniform(0.0, 2 * np.pi, boundary="periodic"), dec=Cosine(),
                psi=Uniform(0.0, np.pi, boundary="periodic"))


def _bbh_prior():
    from bilby.core.prior import PowerLaw, PriorDict, Uniform
    return PriorDict(dict(
        chirp_mass=Uniform(20.0, 40.0),          # >=20 Msun keeps the chirp inside 4 s from 20 Hz
        mass_ratio=Uniform(0.5, 1.0),
        luminosity_distance=PowerLaw(alpha=2, minimum=300.0, maximum=1500.0),
        phase=Uniform(0.0, 2 * np.pi, boundary="periodic"),
        chi_1=Uniform(-0.8, 0.8),                # signed spin + cos_tilt (hyperwave convention)
        chi_2=Uniform(-0.8, 0.8),
        cos_theta_jn=Uniform(-1.0, 1.0),
        cos_tilt_1=Uniform(-1.0, 1.0),
        cos_tilt_2=Uniform(-1.0, 1.0),
        phi_12=Uniform(0.0, 2 * np.pi, boundary="periodic"),
        phi_jl=Uniform(0.0, 2 * np.pi, boundary="periodic"),
        **_sky_priors()))


def _sg_prior():
    from bilby.core.prior import DeltaFunction, LogUniform, PriorDict, Uniform
    return PriorDict(dict(
        quality=Uniform(3.0, 30.0),
        frequency=Uniform(40.0, 400.0),
        hrss=LogUniform(2.5e-23, 2.5e-22),
        phase=Uniform(0.0, 2 * np.pi, boundary="periodic"),
        eccentricity=DeltaFunction(0.0),         # linearly polarised
        shifts=DeltaFunction(0.0),
        **_sky_priors()))


def _cs_prior():
    from bilby.core.prior import DeltaFunction, LogUniform, PriorDict, Uniform
    return PriorDict(dict(
        power=DeltaFunction(-4.0 / 3.0),         # cusps
        amplitude=LogUniform(1e-21, 1e-20),
        f_high=Uniform(100.0, 1000.0),
        **_sky_priors()))


def _gaussian_prior():
    from bilby.core.prior import DeltaFunction, LogUniform, PriorDict
    return PriorDict(dict(
        hrss=LogUniform(1.5e-19, 1e-18),
        polarization=DeltaFunction(0.0),
        eccentricity=DeltaFunction(0.0),
        duration=LogUniform(5e-4, 3e-3),
        **_sky_priors()))


def _wnb_prior():
    from bilby.core.prior import DeltaFunction, LogUniform, PriorDict, Uniform
    return PriorDict(dict(
        frequency=Uniform(100.0, 400.0),         # centre frequency
        bandwidth=Uniform(50.0, 200.0),
        eccentricity=DeltaFunction(0.0),
        phase=Uniform(0.0, 2 * np.pi, boundary="periodic"),
        int_hdot_squared=LogUniform(3e-39, 1e-37),
        duration=Uniform(0.02, 0.1),
        **_sky_priors()))


# ---------------------------------------------------------------- registry
_BBH_MC, _BBH_Q = chirp_mass_ratio(BBH_M1, BBH_M2)

FAMILIES = {
    "bbh": dict(
        approximant="IMRPhenomPv2", waveform_backend=None,
        parameters=["chirp_mass", "mass_ratio", "luminosity_distance", "psi", "phase",
                    "ra", "dec", "chi_1", "chi_2", "cos_theta_jn", "cos_tilt_1",
                    "cos_tilt_2", "phi_12", "phi_jl"],
        defaults=dict(chirp_mass=_BBH_MC, mass_ratio=_BBH_Q, luminosity_distance=600.0,
                      phase=0.9, chi_1=0.0, chi_2=0.0, cos_theta_jn=float(np.cos(0.4)),
                      cos_tilt_1=1.0, cos_tilt_2=1.0, phi_12=0.0, phi_jl=0.0),
        prior=_bbh_prior, amplitude="luminosity_distance", snr_power=-1.0,
        ellipticity=cbc_ellipticity),
    "sg": dict(
        approximant="SineGaussian", waveform_backend="ml4gw",
        parameters=["quality", "frequency", "hrss", "phase", "eccentricity", "shifts",
                    "psi", "ra", "dec"],
        defaults=dict(hrss=4.2e-22, quality=20.0, frequency=100.0, eccentricity=0.0,
                      phase=0.0, shifts=0.0),
        prior=_sg_prior, amplitude="hrss", snr_power=1.0, ellipticity=_linear),
    "cs": dict(
        approximant="CosmicString", waveform_backend="ml4gw",
        parameters=["power", "amplitude", "f_high", "psi", "ra", "dec"],
        defaults=dict(power=-4.0 / 3.0, amplitude=6.0e-21, f_high=1000.0),
        prior=_cs_prior, amplitude="amplitude", snr_power=1.0, ellipticity=_linear),
    "gaussian": dict(
        approximant="Gaussian", waveform_backend="ml4gw",
        parameters=["hrss", "polarization", "eccentricity", "duration", "psi", "ra", "dec"],
        defaults=dict(hrss=7.7e-19, polarization=0.0, eccentricity=0.0, duration=1.0e-3),
        prior=_gaussian_prior, amplitude="hrss", snr_power=1.0, ellipticity=_linear),
    "wnb": dict(
        approximant="WhiteNoiseBurst", waveform_backend="ml4gw",
        parameters=["frequency", "bandwidth", "eccentricity", "phase", "int_hdot_squared",
                    "psi", "ra", "dec", "duration"],
        defaults=dict(frequency=300.0, bandwidth=100.0, eccentricity=0.0, phase=0.0,
                      int_hdot_squared=1.7e-37, duration=0.05),
        prior=_wnb_prior, amplitude="int_hdot_squared", snr_power=0.5, ellipticity=_linear),
}
NAMES = list(FAMILIES)


# ---------------------------------------------------------------- fixed injections
def parse_param_overrides(items, waveform):
    """``["key=value", ...]`` -> ``{key: float}``, validated against ``waveform``.

    Accepts any parameter the family's injector takes; for ``bbh`` also
    ``mass_1``/``mass_2`` (component masses, converted to chirp_mass/mass_ratio).
    Raises ``ValueError`` on a malformed or unknown key.
    """
    allowed = set(FAMILIES[waveform]["parameters"])
    if waveform == "bbh":
        allowed |= {"mass_1", "mass_2"}
    out = {}
    for item in items or []:
        key, sep, val = item.partition("=")
        key = key.strip()
        if not sep:
            raise ValueError(f"--inj-param expects KEY=VALUE, got {item!r}")
        if key not in allowed:
            raise ValueError(f"unknown {waveform} parameter {key!r}; "
                             f"choose from {sorted(allowed)}")
        out[key] = float(val)
    return out


def injection_parameters(waveform, overrides=None):
    """The family's default injection (``defaults`` + ``DEFAULT_SKY``) with ``overrides``.

    Returns the parameters in the injector's order. Raises ``ValueError`` when both
    mass parametrisations are given for ``bbh``.
    """
    fam = FAMILIES[waveform]
    base = dict(fam["defaults"], **DEFAULT_SKY)
    overrides = dict(overrides or {})
    if waveform == "bbh" and ({"mass_1", "mass_2"} & set(overrides)):
        if {"chirp_mass", "mass_ratio"} & set(overrides):
            raise ValueError("give either mass_1/mass_2 or chirp_mass/mass_ratio, not both")
        base["chirp_mass"], base["mass_ratio"] = chirp_mass_ratio(
            overrides.pop("mass_1", BBH_M1), overrides.pop("mass_2", BBH_M2))
    base.update(overrides)
    return {k: float(base[k]) for k in fam["parameters"]}


# ---------------------------------------------------------------- prior draws
def build_prior(waveform, prior_file=None):
    """Default campaign prior for ``waveform``, with entries from a bilby ``.prior`` file on top."""
    fam = FAMILIES[waveform]
    prior = fam["prior"]()
    if prior_file:
        from bilby.core.prior import PriorDict
        override = PriorDict(filename=prior_file)
        unknown = set(override) - set(fam["parameters"])
        if unknown:
            raise SystemExit(f"--prior-file has keys {sorted(unknown)} that are not "
                             f"{waveform} parameters {fam['parameters']}")
        prior.update(override)
    missing = set(fam["parameters"]) - set(prior)
    if missing:
        raise SystemExit(f"no prior for {sorted(missing)}")
    return prior


def draw_parameters(prior, waveform, rng):
    """One draw from ``prior`` using ``rng`` (inverse-CDF, no bilby global RNG)."""
    return {k: float(prior[k].rescale(rng.uniform())) for k in FAMILIES[waveform]["parameters"]}
