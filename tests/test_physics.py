import numpy as np
import pytest

from transmon_design import (
    FloatingTransmonCircuit,
    QuarterWaveResonator,
    charge_dispersion_hz,
    charging_energy_hz,
    coupling_g_hz,
    cpw_conformal,
    dispersive_shift_hz,
    ej_for_f01,
    josephson_energy_hz,
    lj_for_ej,
    purcell_t1,
    transmon_spectrum,
)


def test_charging_energy_of_80_fF():
    # e^2 / (2 * 80 fF) / h = 242.1 MHz, a textbook value
    assert charging_energy_hz(80e-15) == pytest.approx(242.1e6, rel=1e-3)


def test_josephson_energy_and_inductance_roundtrip():
    ej = josephson_energy_hz(10e-9)
    assert ej == pytest.approx(16.35e9, rel=1e-3)
    assert lj_for_ej(ej) == pytest.approx(10e-9)


def test_cooper_pair_box_limit():
    # E_J = 0 at n_g = 0: levels are 4 E_C n^2 -> 0, 4EC, 4EC, 16EC, 16EC
    spec = transmon_spectrum(250e6, 0.0)
    assert spec.levels_hz[1] == pytest.approx(4 * 250e6)
    assert spec.levels_hz[3] == pytest.approx(16 * 250e6)


@pytest.mark.parametrize("ratio", [30, 50, 80])
def test_transmon_matches_koch_asymptotics(ratio):
    ec = 250e6
    spec = transmon_spectrum(ec, ratio * ec)
    # Koch et al. 2007: f01 ~ sqrt(8 EJ EC) - EC, alpha ~ -EC, <0|n|1> ~ (EJ/8EC)^(1/4)/sqrt(2)
    assert spec.f01 == pytest.approx(np.sqrt(8 * ratio) * ec - ec, rel=0.01)
    assert -1.3 * ec < spec.anharmonicity < -ec
    assert spec.n01 == pytest.approx((ratio / 8) ** 0.25 / np.sqrt(2), rel=0.04)  # leading order only


def test_charge_dispersion_falls_exponentially():
    ec = 250e6
    d = [charge_dispersion_hz(ec, r * ec) for r in (10, 20, 40, 60)]
    assert all(a > 10 * b for a, b in zip(d, d[1:], strict=False))


def test_ej_for_f01_hits_target():
    ec = 270e6
    ej = ej_for_f01(ec, 5.0e9)
    assert transmon_spectrum(ec, ej).f01 == pytest.approx(5.0e9, rel=1e-6)


def test_spectrum_converges_with_charge_cutoff():
    a = transmon_spectrum(250e6, 15e9, ncut=10).levels_hz
    b = transmon_spectrum(250e6, 15e9, ncut=40).levels_hz
    assert np.allclose(a, b, rtol=1e-9)


def test_floating_transmon_network():
    # pads 1 and 2 each 20 fF to ground, 10 fF to each other, pad 1 has 4 fF to the coupler
    c12, c1g, c2g, c13, c23, c3g = 10, 20, 20, 4, 0, 30
    m = (
        np.array(
            [
                [c1g + c12 + c13, -c12, -c13],
                [-c12, c2g + c12 + c23, -c23],
                [-c13, -c23, c3g + c13 + c23],
            ]
        )
        * 1e-15
    )
    circ = FloatingTransmonCircuit.from_maxwell(m, c_j=2e-15)
    assert circ.c12 == pytest.approx(10e-15)
    # C_sigma = CJ + C12 + (C1 C2)/(C1 + C2) with C1 = 24, C2 = 20
    assert circ.c_sigma == pytest.approx((2 + 10 + 24 * 20 / 44) * 1e-15)
    assert circ.c_coupling == pytest.approx(4 * 20 / 44 * 1e-15)
    assert 0 < circ.beta < 1


def test_symmetric_coupler_gives_no_coupling():
    m = np.array([[40, -10, -5], [-10, 40, -5], [-5, -5, 30]]) * 1e-15
    assert FloatingTransmonCircuit.from_maxwell(m).c_coupling == pytest.approx(0.0, abs=1e-20)


def test_asymmetric_matrix_rejected():
    with pytest.raises(ValueError):
        FloatingTransmonCircuit.from_maxwell(np.array([[1, -0.5, 0], [-0.1, 1, 0], [0, 0, 1]]) * 1e-15)


def test_cpw_conformal_mapping_reference_values():
    # 10/6 um CPW on 500 um silicon is the classic ~50 ohm line, eps_eff ~ (11.45+1)/2
    ee, z0 = cpw_conformal(10, 6, 500, 11.45)
    assert z0 == pytest.approx(50.9, abs=0.3)
    assert ee == pytest.approx((11.45 + 1) / 2, rel=0.01)


def test_quarter_wave_resonator():
    r = QuarterWaveResonator(7e9, 50.0, 6.225)
    assert r.length == pytest.approx(4.29e-3, rel=0.01)
    assert r.c_r == pytest.approx(357e-15, rel=0.01)
    assert 1e-6 < r.v_rms < 5e-6  # microvolt-scale vacuum fluctuations


def test_coupling_and_dispersive_shift_scaling():
    r = QuarterWaveResonator(7e9, 50.0, 6.225)
    g1 = coupling_g_hz(0.05, r, 1.1)
    g2 = coupling_g_hz(0.10, r, 1.1)
    assert g2 == pytest.approx(2 * g1)
    chi = dispersive_shift_hz(50e6, 5e9, -300e6, 7e9)
    assert chi < 0  # qubit below resonator with negative anharmonicity
    assert purcell_t1(50e6, 5e9, 7e9, 1e6) > purcell_t1(100e6, 5e9, 7e9, 1e6)
