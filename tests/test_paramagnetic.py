"""Tests for pseudocontact shifts (synth_nmr.paramagnetic).

Expected values are worked out by hand from the angular form of the PCS
equation,

    PCS = 1e6 / (12 pi r^3) * [dchi_ax (3 cos^2 theta - 1)
                               + 3/2 dchi_rh sin^2 theta cos 2 phi]

with dchi in m^3 and r in m, not from the module's tensor implementation.
For dchi_ax = 1e-32 m^3 at r = 10 Angstrom (1e-9 m) the prefactor is
1e6 * 1e-32 / (12 pi * 1e-27) = 10 / (12 pi) = 0.265258 ppm, so a nucleus on
the z axis (3 cos^2 theta - 1 = 2) has PCS = 0.530516 ppm.
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import biotite.structure as struc
import numpy as np
import pytest

import synth_nmr
from synth_nmr.paramagnetic import calculate_pcs
from synth_nmr.rdc import _rotation_from_zyz, _zyz_euler_angles

# 1e6 * 1e-32 / (12 * pi * (10e-10)**3): the PCS scale, in ppm, for
# dchi = 1 x 10^-32 m^3 at 10 Angstrom.
UNIT_AT_10A = 1e6 * 1e-32 / (12 * np.pi * 1e-27)


#: Atom positions as either a list of triples or an (n, 3) array: the tests
#: pass both forms to the helper below.
Positions = Union[Sequence[Sequence[float]], np.ndarray]


def _atoms(
    positions: Positions,
    names: Optional[Sequence[str]] = None,
    chain_ids: Optional[Sequence[str]] = None,
) -> struc.AtomArray:
    """One atom per position, each in its own residue, named 'H' by default."""
    atoms = []
    for i, pos in enumerate(positions):
        atoms.append(
            struc.Atom(
                coord=pos,
                atom_name=names[i] if names else "H",
                element="H",
                res_id=i + 1,
                res_name="ALA",
                chain_id=chain_ids[i] if chain_ids else "A",
            )
        )
    return struc.array(atoms)


def _pcs_list(structure: struc.AtomArray, **kwargs: Any) -> List[float]:
    """PCS values in atom order, for structures with one atom per residue."""
    result = calculate_pcs(structure, **kwargs)
    return [result[str(a.chain_id)][int(a.res_id)][str(a.atom_name)] for a in structure]


def test_hand_computed_scale() -> None:
    # Sanity check on the constant the other tests rely on.
    assert UNIT_AT_10A == pytest.approx(0.2652582, rel=1e-6)


# --- Angular dependence (axial tensor) ------------------------------------------


def test_axial_tensor_on_and_off_the_z_axis() -> None:
    magic = np.degrees(np.arccos(1 / np.sqrt(3)))  # 54.7356 degrees
    t = np.radians(magic)
    positions = [
        [0, 0, 10],  # theta = 0:   3cos^2 - 1 = 2
        [0, 0, -10],  # theta = 180: same as theta = 0
        [10, 0, 0],  # theta = 90:  3cos^2 - 1 = -1
        [0, 10, 0],  # theta = 90, phi = 90: axial tensor ignores phi
        [10 * np.sin(t), 0, 10 * np.cos(t)],  # magic angle: zero
    ]
    pcs = _pcs_list(_atoms(positions), metal_position=[0, 0, 0], delta_chi_ax=1.0)
    assert pcs[0] == pytest.approx(0.530516, rel=1e-5)
    assert pcs[1] == pytest.approx(pcs[0])
    assert pcs[2] == pytest.approx(-0.265258, rel=1e-5)
    assert pcs[3] == pytest.approx(pcs[2])
    # Not exactly zero: biotite stores coordinates as float32.
    assert pcs[4] == pytest.approx(0.0, abs=1e-6)


def test_axial_tensor_at_an_intermediate_angle() -> None:
    # theta = 30 degrees: 3 cos^2(30) - 1 = 3 * 0.75 - 1 = 1.25
    t = np.radians(30.0)
    pos = [[10 * np.sin(t), 0, 10 * np.cos(t)]]
    (pcs,) = _pcs_list(_atoms(pos), metal_position=[0, 0, 0], delta_chi_ax=4.0)
    assert pcs == pytest.approx(4.0 * 1.25 * UNIT_AT_10A, rel=1e-6)


# --- Distance dependence -----------------------------------------------------------


@pytest.mark.parametrize("r, factor", [(5.0, 8.0), (10.0, 1.0), (20.0, 1 / 8), (40.0, 1 / 64)])
def test_pcs_falls_off_as_inverse_cube(r: float, factor: float) -> None:
    (pcs,) = _pcs_list(_atoms([[0, 0, r]]), metal_position=[0, 0, 0], delta_chi_ax=1.0)
    assert pcs == pytest.approx(2 * UNIT_AT_10A * factor, rel=1e-6)


# --- Rhombic component -----------------------------------------------------------------


def test_rhombic_term_on_the_x_and_y_axes() -> None:
    # dchi_ax = 1, dchi_rh = 0.5, r = 10 A, theta = 90 (so sin^2 = 1):
    #   on x (phi = 0,  cos 2phi = +1): -1 + 1.5 * 0.5 = -0.25
    #   on y (phi = 90, cos 2phi = -1): -1 - 1.5 * 0.5 = -1.75
    #   on z: the rhombic term vanishes, 2
    positions = [[10, 0, 0], [0, 10, 0], [0, 0, 10]]
    pcs = _pcs_list(_atoms(positions), metal_position=[0, 0, 0], delta_chi_ax=1.0, delta_chi_rh=0.5)
    assert pcs[0] == pytest.approx(-0.25 * UNIT_AT_10A, rel=1e-6)
    assert pcs[1] == pytest.approx(-1.75 * UNIT_AT_10A, rel=1e-6)
    assert pcs[2] == pytest.approx(2.0 * UNIT_AT_10A, rel=1e-6)


def test_purely_rhombic_tensor_at_phi_45_is_zero() -> None:
    # cos(2 * 45 degrees) = 0, and the axial term is off.
    pos = [[10 / np.sqrt(2), 10 / np.sqrt(2), 0]]
    (pcs,) = _pcs_list(_atoms(pos), metal_position=[0, 0, 0], delta_chi_ax=0.0, delta_chi_rh=3.0)
    assert pcs == pytest.approx(0.0, abs=1e-12)


# --- Sign convention -----------------------------------------------------------------


def test_sign_convention_positive_axial_lobes() -> None:
    """Positive dchi_ax: positive along z (the axial lobes), negative at the equator."""
    pcs = _pcs_list(_atoms([[0, 0, 12], [12, 0, 0]]), metal_position=[0, 0, 0], delta_chi_ax=2.0)
    assert pcs[0] > 0
    assert pcs[1] < 0


def test_negative_delta_chi_inverts_every_shift() -> None:
    structure = _atoms(np.random.default_rng(0).normal(scale=8, size=(20, 3)))
    plus = _pcs_list(structure, metal_position=[1, 2, 3], delta_chi_ax=5.0, delta_chi_rh=1.5)
    minus = _pcs_list(structure, metal_position=[1, 2, 3], delta_chi_ax=-5.0, delta_chi_rh=-1.5)
    np.testing.assert_allclose(minus, -np.array(plus))


def test_shift_depends_on_nucleus_relative_to_metal_not_on_origin() -> None:
    """The vector runs from the metal to the nucleus: moving both changes nothing."""
    rng = np.random.default_rng(1)
    positions = rng.normal(scale=8, size=(15, 3))
    metal = np.array([2.0, -1.0, 4.0])
    shift = np.array([30.0, -12.0, 7.0])
    kw = dict(delta_chi_ax=3.0, delta_chi_rh=1.0, euler_angles=(10, 40, 70))
    a = _pcs_list(_atoms(positions), metal_position=metal, **kw)
    b = _pcs_list(_atoms(positions + shift), metal_position=metal + shift, **kw)
    # float32 coordinates limit agreement, most for atoms close to the metal.
    np.testing.assert_allclose(a, b, rtol=1e-4)


def test_metal_offset_from_origin_hand_value() -> None:
    # Metal at (5, 5, 5), nucleus 10 A above it along z.
    (pcs,) = _pcs_list(_atoms([[5, 5, 15]]), metal_position=[5, 5, 5], delta_chi_ax=1.0)
    assert pcs == pytest.approx(2 * UNIT_AT_10A, rel=1e-6)


# --- Orientation ----------------------------------------------------------------------


def test_euler_rotation_moves_the_principal_axis() -> None:
    # Ry(90) carries the principal z axis onto the molecular +x axis, so a
    # nucleus on x now sees the axial maximum and one on z the equatorial value.
    pcs = _pcs_list(
        _atoms([[10, 0, 0], [0, 0, 10]]),
        metal_position=[0, 0, 0],
        delta_chi_ax=1.0,
        euler_angles=(0.0, 90.0, 0.0),
    )
    assert pcs[0] == pytest.approx(2 * UNIT_AT_10A, rel=1e-6)
    assert pcs[1] == pytest.approx(-UNIT_AT_10A, rel=1e-6)


def test_rotating_tensor_and_structure_together_changes_nothing() -> None:
    rng = np.random.default_rng(2)
    positions = rng.normal(scale=10, size=(25, 3))
    angles = (35.0, 70.0, -110.0)
    rotation = _rotation_from_zyz(*angles)
    kw = dict(metal_position=[0, 0, 0], delta_chi_ax=6.0, delta_chi_rh=2.0)
    in_pas = _pcs_list(_atoms(positions), **kw)
    rotated = _pcs_list(_atoms(positions @ rotation.T), euler_angles=angles, **kw)
    np.testing.assert_allclose(rotated, in_pas, rtol=1e-4)


@pytest.mark.parametrize("angles", [(0, 0, 0), (30, 45, 60), (-150, 120, 10), (90, 90, 90)])
def test_rotation_helper_is_inverse_of_euler_extraction(angles: Tuple[float, float, float]) -> None:
    rotation = _rotation_from_zyz(*angles)
    assert np.linalg.det(rotation) == pytest.approx(1.0)
    np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(
        _rotation_from_zyz(*_zyz_euler_angles(rotation)), rotation, atol=1e-10
    )


# --- Output layout and atom selection ---------------------------------------------------


def test_nested_layout_and_default_atom_names() -> None:
    structure = _atoms(
        [[0, 0, 10], [0, 0, 11], [0, 0, 12], [10, 0, 0]],
        names=["H", "N", "CA", "H"],
        chain_ids=["A", "A", "A", "B"],
    )
    result = calculate_pcs(structure, metal_position=[0, 0, 0], delta_chi_ax=1.0)
    assert set(result) == {"A", "B"}
    # Residues 1 and 2 have H and N; residue 3's CA is not reported by default.
    assert set(result["A"]) == {1, 2}
    assert set(result["A"][1]) == {"H"}
    assert set(result["A"][2]) == {"N"}
    assert result["B"][4]["H"] == pytest.approx(-UNIT_AT_10A, rel=1e-6)
    assert all(
        isinstance(v, float) for c in result.values() for r in c.values() for v in r.values()
    )


def test_custom_atom_names() -> None:
    structure = _atoms([[0, 0, 10], [0, 0, 12]], names=["H", "CA"])
    result = calculate_pcs(structure, metal_position=[0, 0, 0], delta_chi_ax=1.0, atom_names=["CA"])
    assert result == {"A": {2: {"CA": pytest.approx(2 * UNIT_AT_10A / 1.728, rel=1e-6)}}}


def test_no_matching_atoms_returns_empty(caplog: pytest.LogCaptureFixture) -> None:
    structure = _atoms([[0, 0, 10]], names=["CA"])
    assert calculate_pcs(structure, metal_position=[0, 0, 0], delta_chi_ax=1.0) == {}
    assert "No atoms named" in caplog.text


def test_empty_structure_returns_empty() -> None:
    empty: struc.AtomArray = struc.AtomArray(0)
    assert calculate_pcs(empty, metal_position=[0, 0, 0], delta_chi_ax=1.0) == {}


def test_atom_at_the_metal_is_skipped(caplog: pytest.LogCaptureFixture) -> None:
    structure = _atoms([[0, 0, 0], [0, 0, 10]])
    result = calculate_pcs(structure, metal_position=[0, 0, 0], delta_chi_ax=1.0)
    assert 1 not in result["A"]
    assert result["A"][2]["H"] == pytest.approx(2 * UNIT_AT_10A, rel=1e-6)
    assert "exactly at the metal position" in caplog.text


def test_zero_tensor_gives_zero_shifts() -> None:
    structure = _atoms(np.random.default_rng(3).normal(scale=8, size=(10, 3)))
    pcs = _pcs_list(structure, metal_position=[0, 0, 0], delta_chi_ax=0.0)
    np.testing.assert_allclose(pcs, 0.0)


# --- Validation ---------------------------------------------------------------------


def test_rejects_non_atomarray() -> None:
    with pytest.raises(TypeError, match="AtomArray"):
        # Deliberately the wrong type, to check the error path.
        calculate_pcs("nope", metal_position=[0, 0, 0], delta_chi_ax=1.0)  # type: ignore[arg-type]


@pytest.mark.parametrize("metal", [[0, 0], [0, 0, 0, 0], [0, np.nan, 0], "origin"])
def test_rejects_bad_metal_position(metal: Any) -> None:
    with pytest.raises(ValueError, match="metal_position"):
        calculate_pcs(_atoms([[0, 0, 10]]), metal_position=metal, delta_chi_ax=1.0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"delta_chi_ax": np.inf},
        {"delta_chi_ax": "1"},
        {"delta_chi_ax": True},
        {"delta_chi_ax": 1.0, "delta_chi_rh": np.nan},
    ],
)
def test_rejects_bad_tensor_components(kwargs: Dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="delta_chi"):
        calculate_pcs(_atoms([[0, 0, 10]]), metal_position=[0, 0, 0], **kwargs)


@pytest.mark.parametrize("angles", [(0, 0), (0, np.nan, 0), "level"])
def test_rejects_bad_euler_angles(angles: Tuple[float, float, float]) -> None:
    with pytest.raises(ValueError, match="euler_angles"):
        calculate_pcs(
            _atoms([[0, 0, 10]]), metal_position=[0, 0, 0], delta_chi_ax=1.0, euler_angles=angles
        )


def test_exported_from_package() -> None:
    assert synth_nmr.calculate_pcs is calculate_pcs
