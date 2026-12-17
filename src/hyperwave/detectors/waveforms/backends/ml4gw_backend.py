"""ml4gw / Torch waveform backend (batched, optional).

``ML4GWWaveform`` generates a whole batch of polarisations in a single Torch
call, which is the natural fast path on GPU. ml4gw exposes *time-domain*
generators, so this backend produces time-domain plus/cross and FFTs them to the
analysis grid using HyperWave's :func:`~hyperwave.detectors.strain.nfft`
convention. Detector projection is then done by
:class:`~hyperwave.detectors.waveforms.template.Template` exactly as for the LAL
backend, so both backends share one (continuous-phase) time-delay convention.

Supported families:

* CBC (:class:`ML4GWCBCWaveform`): ``IMRPhenomD``, ``IMRPhenomPv2``, ``TaylorF2``.
* Single bursts (:class:`ML4GWBurstWaveform`): ``SineGaussian``, ``MorletGabor``,
  ``WhiteNoiseBurst``, ``CosmicString``, ``Gaussian``.
* Multi-component bursts (:class:`ML4GWMultiBurstWaveform`):
  ``MultiSineGaussian``, ``MultiMorletGabor`` (ml4gw ``MultiWaveform`` wrapping
  the single-burst generator).

Time reference: the CBC coalescence and the burst centre (``shifts = 0``) are
both referenced back to ``t = 0`` so that ``geocent_time`` in the template
projection places the merger / burst centre at that GPS time.

.. warning::

   This backend is **experimental**. ml4gw cannot be installed on Python 3.13
   (it requires ``python < 3.13``), so it is untested in such environments, and
   the merger time/phase reference relative to the bit-exact LAL backend must be
   validated (``tests/test_waveform_backends.py``) before production use. The LAL
   backend is the default.
"""

from __future__ import annotations

import re

import numpy as np

from ....ml4gw import require_ml4gw_modules, resolve_torch_device
from .base import (WaveformBackend, normalize_intrinsic_batch, INTRINSIC_PARAMETERS_SG,
                   INTRINSIC_PARAMETERS_CS, INTRINSIC_PARAMETERS_GAUSSIAN, INTRINSIC_PARAMETERS_WNB,
                   INTRINSIC_PARAMETERS_MG, INTRINSIC_PARAMETERS_CBC)

from ..parameters import HyperwaveToCBC

CBC_APPROXIMANTS = ("IMRPhenomD", "IMRPhenomPv2", "TaylorF2")
BURST_APPROXIMANTS = ("SineGaussian", "MorletGabor", "WhiteNoiseBurst", "CosmicString", "Gaussian")
#: multi-component approximant -> single-burst generator it sums
MULTI_APPROXIMANTS = {"MultiSineGaussian": "SineGaussian", "MultiMorletGabor": "MorletGabor"}

ML4GW_APPROXIMANTS = CBC_APPROXIMANTS + BURST_APPROXIMANTS + tuple(MULTI_APPROXIMANTS)

_PARAMETER_MAP = {
    "IMRPhenomD": INTRINSIC_PARAMETERS_CBC,
    "IMRPhenomPv2": INTRINSIC_PARAMETERS_CBC,
    "TaylorF2": INTRINSIC_PARAMETERS_CBC,
    "SineGaussian": INTRINSIC_PARAMETERS_SG,
    "MorletGabor": INTRINSIC_PARAMETERS_MG,
    "WhiteNoiseBurst": INTRINSIC_PARAMETERS_WNB,
    "CosmicString": INTRINSIC_PARAMETERS_CS,
    "Gaussian": INTRINSIC_PARAMETERS_GAUSSIAN,
}


def _chirp_mass_mass_ratio(mass_1, mass_2):
    total = mass_1 + mass_2
    chirp_mass = (mass_1 * mass_2) ** 0.6 / total**0.2
    mass_ratio = mass_2 / mass_1
    return chirp_mass, mass_ratio


def _batch_size(params):
    """Number of sources in a parameter dict (leading axis of the largest entry)."""
    n = 1
    for value in params.values():
        arr = np.asarray(value)
        if arr.ndim >= 1:
            n = max(n, arr.shape[0])
    return n


class ML4GWWaveform(WaveformBackend):
    def __init__(
        self,
        frequency_array,
        approximant="IMRPhenomPv2",
        reference_frequency=50.0,
        minimum_frequency=20.0,
        *,
        duration,
        sampling_rate,
        right_pad=0.0,
        gpu=False,
        torch_device=None,
    ):
        approximant = str(approximant).strip("'\"")
        if approximant not in ML4GW_APPROXIMANTS:
            raise ValueError(
                f"ml4gw backend supports {ML4GW_APPROXIMANTS}, not {approximant!r}. "
                "Use the LAL backend for this approximant."
            )
        self.frequency_array = np.asarray(frequency_array, dtype=float)
        self.approximant_name = approximant
        self.reference_frequency = float(reference_frequency)
        self.minimum_frequency = float(minimum_frequency)
        self.duration = float(duration)
        self.sampling_rate = float(sampling_rate)
        self.right_pad = float(right_pad)

        self._modules = require_ml4gw_modules()
        self._device = resolve_torch_device(gpu=gpu, device=torch_device)

        # single-burst generator class (for Multi* this is the component generator)
        base = MULTI_APPROXIMANTS.get(approximant, approximant)
        self._intrinsic_parameters = _PARAMETER_MAP[base]
        self._approximant = getattr(self._modules, base)

    def _tensor(self, values):
        torch = self._modules.torch
        return torch.as_tensor(np.array(values, dtype=float), dtype=torch.float64, device=self._device)

    def parameter_adapter(self, batch):
        raise NotImplementedError

    def _normalize(self, params):
        """Return ``(n, batch)`` with every intrinsic parameter as an ``(n,)`` array."""
        n = _batch_size(params)
        return n, normalize_intrinsic_batch(params, n, self._intrinsic_parameters)

    def _reference_time(self):
        """Time (s from the window start) that is referenced back to ``t = 0``."""
        raise NotImplementedError

    def _phase_correction(self, hp_fd, hc_fd, batch):
        """Override in subclasses if additional phase corrections are needed"""
        return hp_fd, hc_fd

    def _fft_correction(self, hp_fd, hc_fd, hp):
        torch = self._modules.torch
        # ml4gw places the CBC coalescence / burst centre at ``_reference_time()``
        # within the window. The template's geocent_time projection expects it at
        # t=0, so reference it back: H(f) -> H(f) * exp(+2j pi f t_c). Without this
        # the geocent placement is applied on top of the in-window offset.
        t_c = float(self._reference_time())
        # float64: rfftfreq defaults to float32, which costs ~1e-4 in the phase
        freqs = torch.fft.rfftfreq(
            hp.shape[-1], d=1.0 / self.sampling_rate, dtype=torch.float64, device=hp_fd.device
        )
        ang = (2.0 * np.pi * t_c) * freqs
        phase = torch.complex(torch.cos(ang), torch.sin(ang))
        hp_fd = hp_fd * phase
        hc_fd = hc_fd * phase
        return hp_fd, hc_fd

    def polarizations(self, params):
        torch = self._modules.torch
        n, batch = self._normalize(params)

        waveform_params = self.parameter_adapter(batch)
        with torch.no_grad():
            hc, hp = self._generator(**waveform_params)  # (N, T) each
            hp = hp.to(torch.float64)
            hc = hc.to(torch.float64)

            # FFT to single-sided / fs convention on the analysis grid
            hp_fd = torch.fft.rfft(hp, dim=-1) / self.sampling_rate
            hc_fd = torch.fft.rfft(hc, dim=-1) / self.sampling_rate

            hp_fd, hc_fd = self._fft_correction(hp_fd, hc_fd, hp)

        hp_fd = hp_fd.detach().cpu().numpy()
        hc_fd = hc_fd.detach().cpu().numpy()

        hp_fd, hc_fd = self._phase_correction(hp_fd, hc_fd, batch)
        n_freq = len(self.frequency_array)
        hp_out = np.zeros((n, n_freq), dtype=complex)
        hc_out = np.zeros((n, n_freq), dtype=complex)
        m = min(n_freq, hp_fd.shape[-1])
        hp_out[:, :m] = hp_fd[:, :m]
        hc_out[:, :m] = hc_fd[:, :m]
        return hp_out, hc_out


class ML4GWCBCWaveform(ML4GWWaveform):
    def __init__(
        self,
        *args,
        **kwargs
    ):
        super().__init__(*args, **kwargs)
        if self.approximant_name not in CBC_APPROXIMANTS:
            raise ValueError(f"{self.approximant_name!r} is not a CBC approximant.")
        self._approximant = self._approximant().to(self._device)

        self._generator = self._modules.TimeDomainCBCWaveformGenerator(
            approximant=self._approximant,
            sample_rate=self.sampling_rate,
            duration=self.duration,
            f_min=self.minimum_frequency,
            f_ref=self.reference_frequency,
            right_pad=self.right_pad,
        ).to(self._device)

    def _tensor(self, values):
        # ml4gw's CBC approximants build float32 constants internally (e.g. the
        # torch.heaviside calls in phenom_d.py) and fail on float64 inputs
        torch = self._modules.torch
        return torch.as_tensor(np.array(values, dtype=float), dtype=torch.float32, device=self._device)

    def _reference_time(self):
        # TimeDomainCBCWaveformGenerator puts the coalescence at duration - right_pad
        return self.duration - self.right_pad

    def parameter_adapter(self, batch):
        mass_1 = batch["mass_1"]
        mass_2 = batch["mass_2"]
        chirp_mass, mass_ratio = _chirp_mass_mass_ratio(mass_1, mass_2)

        params = {
            "chirp_mass": self._tensor(chirp_mass),
            "mass_ratio": self._tensor(mass_ratio),
            "mass_1": self._tensor(mass_1),
            "mass_2": self._tensor(mass_2),
            "distance": self._tensor(batch["luminosity_distance"]),
            "phic": self._tensor(batch["phase"]),
        }

        if self.approximant_name == "IMRPhenomPv2":
            incl, s1x, s1y, s1z, s2x, s2y, s2z = self._modules.bilby_spins_to_lalsim(
                theta_jn=self._tensor(batch["theta_jn"]),
                phi_jl=self._tensor(batch["phi_jl"]),
                tilt_1=self._tensor(batch["tilt_1"]),
                tilt_2=self._tensor(batch["tilt_2"]),
                phi_12=self._tensor(batch["phi_12"]),
                a_1=self._tensor(batch["a_1"]),
                a_2=self._tensor(batch["a_2"]),
                mass_1=self._tensor(mass_1),
                mass_2=self._tensor(mass_2),
                f_ref=self.reference_frequency,
                phi_ref=self._tensor(batch["phase"]),
            )
            params.update(
                inclination=incl, s1x=s1x, s1y=s1y, s1z=s1z, s2x=s2x, s2y=s2y, s2z=s2z
            )
        else:  # aligned-spin approximants
            chi1z = batch["a_1"] * np.cos(batch["tilt_1"])
            chi2z = batch["a_2"] * np.cos(batch["tilt_2"])
            params.update(
                inclination=self._tensor(batch["theta_jn"]),
                chi1=self._tensor(chi1z),
                chi2=self._tensor(chi2z),
                s1z=self._tensor(chi1z),
                s2z=self._tensor(chi2z),
            )
        return params

    def _phase_correction(self, hp_fd, hc_fd, batch):
        # ml4gw applies the coalescence phase with the opposite sign and a pi
        # offset relative to LAL: empirically arg<h_LAL | h_ml4gw> = pi - 2*phase
        # (independent of inclination/sky), so rotate each waveform by
        # exp(+i(2*phase - pi)) to match the LAL phase convention.
        ph = np.asarray(batch["phase"], dtype=float).reshape(-1)
        corr = np.exp(1j * (2.0 * ph - np.pi))[:, None]
        return hp_fd * corr, hc_fd * corr

    def polarizations(self, params):
        return super().polarizations(HyperwaveToCBC.convert(params))


class ML4GWBurstWaveform(ML4GWWaveform):
    """Single-component ml4gw burst (SineGaussian, MorletGabor, WNB, CosmicString, Gaussian).

    ``generator_kwargs`` are forwarded to the ml4gw generator's constructor, e.g.
    ``{"polarized": True, "seed": 0}`` for ``WhiteNoiseBurst`` or
    ``{"f_low": 10.0}`` for ``CosmicString``.
    """

    def __init__(
        self,
        *args,
        generator_kwargs=None,
        **kwargs
    ):
        super().__init__(*args, **kwargs)
        if self.approximant_name not in BURST_APPROXIMANTS:
            raise ValueError(
                f"{self.approximant_name!r} is not a single-burst approximant; "
                "use ML4GWMultiBurstWaveform for multi-component bursts."
            )
        self.generator_kwargs = dict(generator_kwargs or {})
        self._generator = self._approximant(
            self.sampling_rate, self.duration, **self.generator_kwargs
        ).to(self._device)

    def _reference_time(self):
        # ml4gw bursts are centred (shifts = 0) on the middle of the window
        return self.duration / 2.0

    def parameter_adapter(self, batch):
        return {k: self._tensor(v) for k, v in batch.items() if k in self._intrinsic_parameters}


class ML4GWMultiBurstWaveform(ML4GWWaveform):
    """Sum of ``K`` burst components per source via ml4gw's ``MultiWaveform``.

    Per-component parameters can be given either as ``(N, K)`` arrays under the
    bare name (``frequency``) or as ``K`` separate ``(N,)`` arrays with an index
    suffix (``frequency_0``, ``frequency_1``, ...), which is what a flat
    :class:`Template` parameter list produces. Parameters given only as ``(N,)``
    under the bare name are shared by all components.

    With ``generator_kwargs={"norm": True}`` (default) the summed waveform is
    rescaled to ``hrss_tot``; with ``norm=False`` ``hrss_tot`` is not needed and
    the component amplitudes (``hrss`` / ``amplitude``) are used as given.
    Components padded with NaN are dropped from the sum.
    """

    def __init__(
        self,
        *args,
        generator_kwargs=None,
        **kwargs
    ):
        super().__init__(*args, **kwargs)
        if self.approximant_name not in MULTI_APPROXIMANTS:
            raise ValueError(f"{self.approximant_name!r} is not a multi-component approximant.")
        self.generator_kwargs = dict(generator_kwargs or {})
        self.norm = bool(self.generator_kwargs.pop("norm", True))
        component = self._approximant(
            self.sampling_rate, self.duration, **self.generator_kwargs
        )
        self._generator = self._modules.MultiWaveform(
            component, self.sampling_rate, self.duration, norm=self.norm
        ).to(self._device)

    def _reference_time(self):
        return self.duration / 2.0

    def _normalize(self, params):
        n = _batch_size(params)
        out = {}
        for key in self._intrinsic_parameters:
            value = self._gather(params, key, n)
            if value is not None:
                out[key] = value
        if not any(v.ndim == 2 for v in out.values()):
            raise KeyError(
                f"{self.approximant_name} needs at least one per-component parameter, given "
                "as an (N, K) array or as indexed keys like 'frequency_0', 'frequency_1'."
            )
        if self.norm:
            if "hrss_tot" not in params:
                raise KeyError(f"Missing 'hrss_tot' for {self.approximant_name} (norm=True).")
            out["hrss_tot"] = np.broadcast_to(
                np.asarray(params["hrss_tot"], dtype=float).reshape(-1), (n,)
            ).copy()
        else:
            out["hrss_tot"] = np.zeros(n)
        return n, out

    @staticmethod
    def _gather(params, key, n):
        if key in params:
            value = np.asarray(params[key], dtype=float)
            if value.ndim == 2:
                return np.broadcast_to(value, (n, value.shape[1])).copy()
            return np.broadcast_to(value.reshape(-1), (n,)).copy()
        pattern = re.compile(rf"^{re.escape(key)}_(\d+)$")
        indexed = sorted(
            ((int(m.group(1)), k) for k in params if (m := pattern.match(k))),
        )
        if indexed:
            cols = [np.broadcast_to(np.asarray(params[k], dtype=float).reshape(-1), (n,))
                    for _, k in indexed]
            return np.stack(cols, axis=1)
        from .base import INTRINSIC_DEFAULTS
        if key in INTRINSIC_DEFAULTS:
            return np.full(n, INTRINSIC_DEFAULTS[key], dtype=float)
        raise KeyError(f"Missing required intrinsic parameter {key!r}.")

    def parameter_adapter(self, batch):
        return {k: self._tensor(v) for k, v in batch.items()}


__all__ = ["ML4GWWaveform", "ML4GWCBCWaveform", "ML4GWBurstWaveform", "ML4GWMultiBurstWaveform",
           "ML4GW_APPROXIMANTS", "CBC_APPROXIMANTS", "BURST_APPROXIMANTS", "MULTI_APPROXIMANTS"]
