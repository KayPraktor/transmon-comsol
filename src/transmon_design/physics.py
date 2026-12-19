"""Transmon and CPW-resonator physics used to turn COMSOL capacitances into qubit parameters.

Units: SI internally; energies are returned as frequencies in Hz (E / h).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import ellipk

E = 1.602176634e-19  # elementary charge (C)
H = 6.62607015e-34  # Planck constant (J s)
HBAR = H / (2 * np.pi)
PHI0 = H / (2 * E)  # flux quantum (Wb)
EPS0 = 8.8541878128e-12
C0 = 299_792_458.0


# --------------------------------------------------------------------------- energies
def charging_energy_hz(c_sigma: float) -> float:
    """``E_C / h = e^2 / (2 C h)``."""
    return E**2 / (2 * c_sigma) / H


def josephson_energy_hz(l_j: float) -> float:
    """``E_J / h = (Phi0 / 2pi)^2 / (L_J h)``."""
    return (PHI0 / (2 * np.pi)) ** 2 / l_j / H


def lj_for_ej(ej_hz: float) -> float:
    """Junction inductance that gives a target ``E_J / h``."""
    return (PHI0 / (2 * np.pi)) ** 2 / (ej_hz * H)


# --------------------------------------------------------------------------- transmon
@dataclass(frozen=True)
class TransmonSpectrum:
    ec_hz: float
    ej_hz: float
    levels_hz: np.ndarray  # E_k - E_0, k = 0..n-1
    n01: float  # |<0|n|1>| charge matrix element
    n12: float

    @property
    def f01(self) -> float:
        return float(self.levels_hz[1])

    @property
    def f12(self) -> float:
        return float(self.levels_hz[2] - self.levels_hz[1])

    @property
    def anharmonicity(self) -> float:
        return self.f12 - self.f01

    @property
    def ej_over_ec(self) -> float:
        return self.ej_hz / self.ec_hz


def transmon_spectrum(ec_hz: float, ej_hz: float, ng: float = 0.0, ncut: int = 30, nlev: int = 6) -> TransmonSpectrum:
    """Exact diagonalisation of ``H = 4 E_C (n - n_g)^2 - E_J cos(phi)`` in the charge basis.

    ``cos(phi)`` couples neighbouring charge states with amplitude ``E_J / 2``.
    """
    n = np.arange(-ncut, ncut + 1)
    ham = np.diag(4 * ec_hz * (n - ng) ** 2) - 0.5 * ej_hz * (np.eye(n.size, k=1) + np.eye(n.size, k=-1))
    vals, vecs = np.linalg.eigh(ham)
    nop = np.diag(n.astype(float))
    n01 = abs(vecs[:, 0] @ nop @ vecs[:, 1])
    n12 = abs(vecs[:, 1] @ nop @ vecs[:, 2])
    return TransmonSpectrum(ec_hz, ej_hz, vals[:nlev] - vals[0], float(n01), float(n12))


def charge_dispersion_hz(ec_hz: float, ej_hz: float) -> float:
    """Peak-to-peak change of f01 with offset charge (sweet spot ng=0 vs ng=0.5)."""
    a = transmon_spectrum(ec_hz, ej_hz, ng=0.0).f01
    b = transmon_spectrum(ec_hz, ej_hz, ng=0.5).f01
    return abs(a - b)


def ej_for_f01(ec_hz: float, f01_target: float) -> float:
    """Solve for the E_J that puts f01 at ``f01_target`` (bisection on the exact spectrum)."""
    lo, hi = 1e6, 1e12
    for _ in range(100):
        mid = np.sqrt(lo * hi)
        if transmon_spectrum(ec_hz, mid).f01 < f01_target:
            lo = mid
        else:
            hi = mid
    return float(np.sqrt(lo * hi))


# --------------------------------------------------------------------------- capacitance network
@dataclass(frozen=True)
class FloatingTransmonCircuit:
    """Lumped circuit extracted from a 3x3 Maxwell matrix [pad1, pad2, coupler] (F).

    The coupler connects to a resonator whose own capacitance is much larger, so for
    the qubit mode it acts like an AC ground: pad-to-coupler capacitance is added to
    pad-to-ground capacitance.
    """

    c12: float  # mutual pad1-pad2
    c1: float  # pad1 to everything else (ground + coupler)
    c2: float
    c13: float  # pad1 -> coupler
    c23: float
    c_j: float  # junction self-capacitance

    @classmethod
    def from_maxwell(cls, cmat: np.ndarray, c_j: float = 2e-15) -> FloatingTransmonCircuit:
        cmat = np.asarray(cmat, dtype=float)
        if cmat.shape != (3, 3):
            raise ValueError("expected a 3x3 Maxwell capacitance matrix")
        if not np.allclose(cmat, cmat.T, rtol=1e-3, atol=1e-18):
            raise ValueError("Maxwell matrix must be symmetric")
        c12, c13, c23 = -cmat[0, 1], -cmat[0, 2], -cmat[1, 2]
        c1 = cmat[0, 0] - c12  # everything from pad1 except the pad2 branch
        c2 = cmat[1, 1] - c12
        return cls(c12=c12, c1=c1, c2=c2, c13=c13, c23=c23, c_j=c_j)

    @property
    def c_sigma(self) -> float:
        """Total capacitance shunting the junction: C_J + C12 + C1*C2/(C1+C2)."""
        return self.c_j + self.c12 + self.c1 * self.c2 / (self.c1 + self.c2)

    @property
    def c_coupling(self) -> float:
        """Effective capacitance between the qubit mode (V1 - V2) and the coupler."""
        return (self.c13 * self.c2 - self.c23 * self.c1) / (self.c1 + self.c2)

    @property
    def beta(self) -> float:
        """Voltage division ratio C_g / C_sigma that sets the qubit-resonator coupling."""
        return abs(self.c_coupling) / self.c_sigma


# --------------------------------------------------------------------------- CPW resonator
def cpw_conformal(w: float, s: float, h: float, eps_r: float) -> tuple[float, float]:
    """(eps_eff, Z0) of a CPW on a substrate of finite thickness ``h`` (conformal mapping).

    Simons, *Coplanar Waveguide Circuits, Components, and Systems*, Eq. 2.29-2.31.
    """

    def kk(k):
        return ellipk(k**2) / ellipk(1 - k**2)  # K(k) / K(k')

    k0 = w / (w + 2 * s)
    k1 = np.sinh(np.pi * w / (4 * h)) / np.sinh(np.pi * (w + 2 * s) / (4 * h))
    eps_eff = 1 + (eps_r - 1) / 2 * kk(k1) / kk(k0)
    z0 = 30 * np.pi / np.sqrt(eps_eff) / kk(k0)
    return float(eps_eff), float(z0)


@dataclass(frozen=True)
class QuarterWaveResonator:
    f_r: float  # resonance frequency (Hz)
    z0: float  # characteristic impedance (ohm)
    eps_eff: float

    @property
    def length(self) -> float:
        """Physical length of the lambda/4 line (m)."""
        return C0 / (4 * self.f_r * np.sqrt(self.eps_eff))

    @property
    def c_r(self) -> float:
        """Lumped capacitance of the lambda/4 mode near resonance: pi / (4 omega Z0)."""
        return np.pi / (4 * 2 * np.pi * self.f_r * self.z0)

    @property
    def v_rms(self) -> float:
        """Zero-point voltage fluctuation at the open end: sqrt(hbar omega / 2 C_r)."""
        return np.sqrt(HBAR * 2 * np.pi * self.f_r / (2 * self.c_r))


def coupling_g_hz(beta: float, resonator: QuarterWaveResonator, n01: float) -> float:
    """Qubit-resonator coupling ``g / 2pi = 2 e beta V_rms <0|n|1> / h``."""
    return 2 * E * beta * resonator.v_rms * n01 / H


def dispersive_shift_hz(g: float, f01: float, alpha: float, f_r: float) -> float:
    """Full dispersive shift chi (Koch et al. 2007): chi = g^2 alpha / (Delta (Delta + alpha))."""
    delta = f01 - f_r
    return g**2 * alpha / (delta * (delta + alpha))


def purcell_t1(g: float, f01: float, f_r: float, kappa_hz: float) -> float:
    """Purcell-limited T1 = (Delta / g)^2 / kappa (single-mode approximation), seconds."""
    delta = f01 - f_r
    return (delta / g) ** 2 / (2 * np.pi * kappa_hz)
