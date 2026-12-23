"""Tests for paramagnetic relaxation enhancements (synth_nmr.paramagnetic).

The main independent check is Battiste & Wagner (Biochemistry 2000, 39,
5355), who give the PRE of an amide proton from a nitroxide (S = 1/2,
g = 2.0023) as

    Gamma_2 = K / r^6 * [4 tau_c + 3 tau_c / (1 + w_H^2 tau_c^2)]

with K = 1.23e-32 cm^6 s^-2. That is the Solomon-Bloembergen Gamma_2 with
the electron-frequency term dropped and the factor 1/15 folded into K.

Hand calculation used below, for r = 15 A = 1.5e-7 cm, tau_c = 10 ns, 600 MHz:
    r^6            = 1.1391e-41 cm^6
    K / r^6        = 1.0802e9 s^-2 (with K = 1.23e-32)
    w_H tau_c      = 2 pi 600e6 * 1e-8 = 37.699
    3 tau_c / (1 + 37.699^2) = 2.109e-11 s
    4 tau_c        = 4e-8 s
    Gamma_2        = 1.0802e9 * 4.0021e-8 = 43.2 s^-1
"""

from typing import Any, Dict, Sequence

import biotite.structure as struc
import numpy as np
import pytest

import synth_nmr
from synth_nmr.paramagnetic import calculate_pre, spin_label_position

MU0_OVER_4PI = 1e-7
GAMMA_H = 267522187.44
GAMMA_N = -27116000.0
MU_B = 9.2740100783e-24
HBAR = 1.0545718176461565e-34


def _atom(
    pos: Sequence[float],
    name: str = "H",
    element: str = "H",
    res_id: int = 1,
    chain: str = "A",
    res_name: str = "ALA",
) -> struc.Atom:
    return struc.Atom(
        coord=pos, atom_name=name, element=element, res_id=res_id, res_name=res_name, chain_id=chain
    )


def _single(pos: Sequence[float], **kw: Any) -> struc.AtomArray:
    return struc.array([_atom(pos, **kw)])


def _value(
    result: Dict[str, Dict[int, Dict[str, float]]],
    chain: str = "A",
    res_id: int = 1,
    name: str = "H",
) -> float:
    return result[chain][res_id][name]


def _sb_hand(
    r_angstrom: float,
    tau_c_ns: float,
    field_mhz: float,
    gamma_i: float,
    rate: str,
    spin: float = 0.5,
    g: float = 2.0023,
) -> float:
    """Solomon-Bloembergen written out independently of the module."""
    tau_c = tau_c_ns * 1e-9
    b0 = 2 * np.pi * field_mhz * 1e6 / GAMMA_H
    w_i = abs(gamma_i) * b0
    w_s = g * MU_B * b0 / HBAR
    k = MU0_OVER_4PI**2 * gamma_i**2 * (g * MU_B) ** 2 * spin * (spin + 1)
    r6 = (r_angstrom * 1e-10) ** 6

    def j(w: float) -> float:
        return tau_c / (1 + (w * tau_c) ** 2)

    if rate == "gamma1":
        return (2 / 15) * k / r6 * (3 * j(w_i) + 7 * j(w_s))
    return (1 / 15) * k / r6 * (4 * tau_c + 3 * j(w_i) + 13 * j(w_s))


# --- Literature value -----------------------------------------------------------


def test_matches_battiste_wagner_constant() -> None:
    """K/15 from first principles reproduces the published 1.23e-32 cm^6 s^-2."""
    k_over_15_m6 = MU0_OVER_4PI**2 * GAMMA_H**2 * (2.0023 * MU_B) ** 2 * 0.75 / 15
    assert k_over_15_m6 * 1e12 == pytest.approx(1.23e-32, rel=5e-3)  # m^6 -> cm^6


def test_gamma2_hand_value_at_15_angstrom() -> None:
    result = calculate_pre(_single([0, 0, 15.0]), label_position=[0, 0, 0], tau_c_ns=10.0)
    # Battiste & Wagner's K is given to three figures, hence the tolerance.
    assert _value(result) == pytest.approx(43.2, rel=5e-3)


def test_gamma2_and_gamma1_match_independent_solomon_bloembergen() -> None:
    structure = _single([3.0, -4.0, 12.0])  # r = 13 A
    for rate in ("gamma2", "gamma1"):
        result = calculate_pre(
            structure, label_position=[0, 0, 0], tau_c_ns=7.5, field_mhz=800.0, rate=rate
        )
        expected = _sb_hand(13.0, 7.5, 800.0, GAMMA_H, rate)
        assert _value(result) == pytest.approx(expected, rel=1e-5)


# --- Distance, motion and field dependence ------------------------------------------


@pytest.mark.parametrize("r, factor", [(7.5, 64.0), (15.0, 1.0), (30.0, 1 / 64)])
def test_inverse_sixth_power(r: float, factor: float) -> None:
    ref = _value(calculate_pre(_single([0, 0, 15.0]), [0, 0, 0], tau_c_ns=10.0))
    val = _value(calculate_pre(_single([0, 0, r]), [0, 0, 0], tau_c_ns=10.0))
    assert val == pytest.approx(ref * factor, rel=1e-5)


def test_direction_does_not_matter() -> None:
    """Unlike a PCS, a PRE from an isotropic electron depends only on distance."""
    positions = [[15, 0, 0], [0, 15, 0], [0, 0, -15], [15 / np.sqrt(3)] * 3]
    structure = struc.array([_atom(p, res_id=i + 1) for i, p in enumerate(positions)])
    result = calculate_pre(structure, [0, 0, 0], tau_c_ns=10.0)
    values = [result["A"][i + 1]["H"] for i in range(4)]
    np.testing.assert_allclose(values, values[0], rtol=1e-5)


def test_extreme_narrowing_gamma1_equals_gamma2() -> None:
    """When every w tau_c << 1, both brackets reduce to 20 tau_c / 15."""
    structure = _single([0, 0, 10.0])
    g1 = _value(calculate_pre(structure, [0, 0, 0], tau_c_ns=1e-6, rate="gamma1"))
    g2 = _value(calculate_pre(structure, [0, 0, 0], tau_c_ns=1e-6, rate="gamma2"))
    assert g1 == pytest.approx(g2, rel=1e-4)


def test_slow_tumbling_gamma2_grows_with_tau_c_and_gamma1_falls() -> None:
    structure = _single([0, 0, 15.0])
    g2 = [_value(calculate_pre(structure, [0, 0, 0], tau_c_ns=t)) for t in (5, 10, 20)]
    g1 = [
        _value(calculate_pre(structure, [0, 0, 0], tau_c_ns=t, rate="gamma1")) for t in (5, 10, 20)
    ]
    # Gamma_2 is dominated by the 4 J(0) = 4 tau_c term: nearly proportional.
    # The 3 J(w_H) term adds about 0.2% at 5 ns, hence the tolerance.
    assert g2[1] / g2[0] == pytest.approx(2.0, rel=5e-3)
    assert g2[2] / g2[1] == pytest.approx(2.0, rel=5e-3)
    # Gamma_1 has only J(w) terms, which fall as 1/tau_c once w tau_c >> 1.
    assert g1[0] > g1[1] > g1[2]


def test_gamma2_is_almost_field_independent_but_gamma1_is_not() -> None:
    structure = _single([0, 0, 15.0])
    g2_600 = _value(calculate_pre(structure, [0, 0, 0], tau_c_ns=10.0, field_mhz=600.0))
    g2_900 = _value(calculate_pre(structure, [0, 0, 0], tau_c_ns=10.0, field_mhz=900.0))
    g1_600 = _value(calculate_pre(structure, [0, 0, 0], 10.0, field_mhz=600.0, rate="gamma1"))
    g1_900 = _value(calculate_pre(structure, [0, 0, 0], 10.0, field_mhz=900.0, rate="gamma1"))
    assert g2_900 == pytest.approx(g2_600, rel=1e-3)
    # J(w_H) ~ 1 / (w_H^2 tau_c) here, so Gamma_1 scales as (600/900)^2.
    assert g1_900 / g1_600 == pytest.approx((600 / 900) ** 2, rel=1e-2)


# --- Nucleus, spin and g-factor --------------------------------------------------------


def test_nitrogen_uses_its_own_gyromagnetic_ratio() -> None:
    structure = _single([0, 0, 15.0], name="N", element="N")
    result = calculate_pre(structure, [0, 0, 0], tau_c_ns=10.0, atom_names=("N",))
    expected = _sb_hand(15.0, 10.0, 600.0, GAMMA_N, "gamma2")
    assert _value(result, name="N") == pytest.approx(expected, rel=1e-5)
    proton = _value(calculate_pre(_single([0, 0, 15.0]), [0, 0, 0], tau_c_ns=10.0))
    # Roughly (gamma_N / gamma_H)^2 ~ 1/97 smaller.
    assert proton / _value(result, name="N") == pytest.approx(97, rel=0.05)


@pytest.mark.parametrize("spin, factor", [(0.5, 1.0), (2.5, 35 / 3), (3.5, 21.0)])
def test_scales_with_s_s_plus_1(spin: float, factor: float) -> None:
    """S(S+1): 0.75 for a nitroxide, 8.75 for Mn(II), 15.75 for Gd(III)."""
    structure = _single([0, 0, 20.0])
    ref = _value(calculate_pre(structure, [0, 0, 0], tau_c_ns=10.0, spin=0.5))
    val = _value(calculate_pre(structure, [0, 0, 0], tau_c_ns=10.0, spin=spin))
    assert val == pytest.approx(ref * factor, rel=1e-6)


def test_g_factor_enters_squared() -> None:
    structure = _single([0, 0, 20.0])
    ref = _value(calculate_pre(structure, [0, 0, 0], tau_c_ns=10.0, g_factor=2.0))
    val = _value(calculate_pre(structure, [0, 0, 0], tau_c_ns=10.0, g_factor=4.0))
    # J(w_S) also changes with g, but it is negligible at tau_c = 10 ns.
    assert val == pytest.approx(4 * ref, rel=1e-6)


def test_rates_are_always_positive() -> None:
    rng = np.random.default_rng(0)
    structure = struc.array(
        [_atom(p, res_id=i + 1) for i, p in enumerate(rng.normal(scale=10, size=(30, 3)))]
    )
    for rate in ("gamma1", "gamma2"):
        result = calculate_pre(structure, [1, 2, 3], tau_c_ns=8.0, rate=rate)
        assert all(v > 0 for r in result["A"].values() for v in r.values())


# --- Output layout and atom selection ----------------------------------------------------


def test_nested_layout_and_default_atoms() -> None:
    structure = struc.array(
        [
            _atom([0, 0, 15], "H", "H", 1, "A"),
            _atom([0, 0, 16], "N", "N", 1, "A"),
            _atom([0, 15, 0], "H", "H", 7, "B"),
        ]
    )
    result = calculate_pre(structure, [0, 0, 0], tau_c_ns=10.0)
    assert set(result) == {"A", "B"}
    assert set(result["A"][1]) == {"H"}  # N is not reported by default
    assert result["B"][7]["H"] == pytest.approx(result["A"][1]["H"], rel=1e-5)


def test_unsupported_element_is_refused() -> None:
    structure = _single([0, 0, 15.0], name="SG", element="S")
    with pytest.raises(ValueError, match="not supported"):
        calculate_pre(structure, [0, 0, 0], tau_c_ns=10.0, atom_names=("SG",))


def test_no_matching_atoms_returns_empty(caplog: pytest.LogCaptureFixture) -> None:
    assert calculate_pre(_single([0, 0, 15.0], name="CA", element="C"), [0, 0, 0], 10.0) == {}
    assert "No atoms named" in caplog.text


def test_atom_at_the_label_is_skipped(caplog: pytest.LogCaptureFixture) -> None:
    structure = struc.array([_atom([0, 0, 0], res_id=1), _atom([0, 0, 15], res_id=2)])
    result = calculate_pre(structure, [0, 0, 0], tau_c_ns=10.0)
    assert 1 not in result["A"]
    assert 2 in result["A"]
    assert "exactly at the label position" in caplog.text


# --- Validation ----------------------------------------------------------------------------


def test_rejects_non_atomarray() -> None:
    with pytest.raises(TypeError, match="AtomArray"):
        # Deliberately the wrong type, to check the error path.
        calculate_pre("nope", [0, 0, 0], tau_c_ns=10.0)  # type: ignore[arg-type]


@pytest.mark.parametrize("label", [[0, 0], [0, np.inf, 0], "here"])
def test_rejects_bad_label_position(label: Any) -> None:
    with pytest.raises(ValueError, match="label_position"):
        calculate_pre(_single([0, 0, 15.0]), label, tau_c_ns=10.0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"tau_c_ns": 0.0},
        {"tau_c_ns": -1.0},
        {"tau_c_ns": "10"},
        {"tau_c_ns": 10.0, "field_mhz": 0},
        {"tau_c_ns": 10.0, "spin": np.nan},
        {"tau_c_ns": 10.0, "g_factor": True},
    ],
)
def test_rejects_bad_parameters(kwargs: Dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="positive"):
        calculate_pre(_single([0, 0, 15.0]), [0, 0, 0], **kwargs)


def test_rejects_unknown_rate() -> None:
    with pytest.raises(ValueError, match="rate"):
        # "R2" is not a rate this function accepts, which is the point.
        calculate_pre(_single([0, 0, 15.0]), [0, 0, 0], tau_c_ns=10.0, rate="R2")  # type: ignore[arg-type]


# --- spin_label_position ---------------------------------------------------------------------


@pytest.fixture
def two_chains() -> struc.AtomArray:
    return struc.array(
        [
            _atom([1, 2, 3], "CA", "C", 10, "A"),
            _atom([4, 5, 6], "CB", "C", 10, "A"),
            _atom([7, 8, 9], "CB", "C", 10, "B"),
            _atom([0, 0, 1], "CA", "C", 11, "A", res_name="GLY"),
        ]
    )


def test_spin_label_position_returns_the_atom(two_chains: struc.AtomArray) -> None:
    np.testing.assert_allclose(spin_label_position(two_chains, 10, chain_id="B"), [7, 8, 9])
    np.testing.assert_allclose(spin_label_position(two_chains, 10, "A", atom_name="CA"), [1, 2, 3])


def test_spin_label_position_ambiguous_without_chain(two_chains: struc.AtomArray) -> None:
    with pytest.raises(ValueError, match="pass 'chain_id'"):
        spin_label_position(two_chains, 10)


def test_spin_label_position_missing_atom(two_chains: struc.AtomArray) -> None:
    with pytest.raises(ValueError, match="No atom 'CB' found in residue 11"):
        spin_label_position(two_chains, 11)
    np.testing.assert_allclose(spin_label_position(two_chains, 11, atom_name="CA"), [0, 0, 1])


def test_spin_label_position_rejects_non_atomarray() -> None:
    with pytest.raises(TypeError, match="AtomArray"):
        # Deliberately the wrong type, to check the error path.
        spin_label_position([1, 2, 3], 10)  # type: ignore[arg-type]


def test_spin_label_position_feeds_calculate_pre(two_chains: struc.AtomArray) -> None:
    structure = struc.array([*two_chains, _atom([4, 5, 21], "H", "H", 20, "A")])
    label = spin_label_position(structure, 10, chain_id="A")
    result = calculate_pre(structure, label, tau_c_ns=10.0)
    assert result["A"][20]["H"] == pytest.approx(
        _sb_hand(15.0, 10.0, 600.0, GAMMA_H, "gamma2"), rel=1e-5
    )


def test_exported_from_package() -> None:
    assert synth_nmr.calculate_pre is calculate_pre
    assert synth_nmr.spin_label_position is spin_label_position
