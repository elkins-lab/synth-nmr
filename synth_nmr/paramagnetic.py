"""Paramagnetic NMR observables: pseudocontact shifts (PCS)."""

# EDUCATIONAL NOTE - Paramagnetic NMR:
# ====================================
# Most NMR observables are short-range. NOEs fade beyond about 5-6 Angstrom and
# J-couplings report on a few bonds. That is not enough to place two domains of
# a protein relative to each other, or a ligand in its binding site.
#
# An unpaired electron changes this. Its magnetic moment is about 658 times
# that of a proton, so its influence on nearby nuclei reaches much further.
# Proteins rarely carry one naturally, so one is attached: a lanthanide ion
# held by a binding peptide or a chemical tag, or a nitroxide spin label on a
# cysteine.
#
# Two effects follow:
#
# 1. Pseudocontact shifts (PCS), from an ion with an ANISOTROPIC magnetic
#    susceptibility (most lanthanides). The time-averaged electron moment is
#    larger along some directions than others, and its dipolar field shifts
#    each nucleus by an amount depending on where the nucleus sits relative
#    to the ion: its distance and its direction. PCS are measurable out to
#    40 Angstrom or more.
#
# 2. Paramagnetic relaxation enhancements (PRE), from any unpaired electron,
#    including an isotropic one such as Gd(III) or a nitroxide. The fluctuating
#    electron moment speeds up nuclear relaxation, broadening peaks as 1/r^6.
#
# This module implements PCS.

import logging
from typing import Dict, Sequence, Tuple

import biotite.structure as struc
import numpy as np

from .rdc import _rotation_from_zyz

logger = logging.getLogger(__name__)

#: The unit in which Delta-chi tensor components are given, in m^3. Lanthanide
#: Delta-chi values are a few to a few tens of 10^-32 m^3, and the literature
#: quotes them in this unit.
DELTA_CHI_UNIT = 1e-32

# Coordinates are in Angstrom; the PCS equation needs metres.
_ANGSTROM = 1e-10


def _delta_chi_tensor(
    delta_chi_ax: float, delta_chi_rh: float, euler_angles: np.ndarray
) -> np.ndarray:
    """
    Build the traceless Delta-chi tensor, in m^3, in the molecular frame.

    In its principal axis system (PAS) the tensor is diagonal. Writing
    ``ax = delta_chi_ax`` and ``rh = delta_chi_rh``:

        chi_zz = 2 ax / 3,  chi_xx = -ax / 3 + rh / 2,  chi_yy = -ax / 3 - rh / 2

    which follows from the definitions ``ax = chi_zz - (chi_xx + chi_yy) / 2``
    and ``rh = chi_xx - chi_yy`` with a zero trace. The rotation built from
    the Euler angles carries the PAS into the molecular frame.
    """
    ax = delta_chi_ax * DELTA_CHI_UNIT
    rh = delta_chi_rh * DELTA_CHI_UNIT
    pas = np.diag([-ax / 3 + rh / 2, -ax / 3 - rh / 2, 2 * ax / 3])
    rotation = _rotation_from_zyz(*euler_angles)
    tensor: np.ndarray = rotation @ pas @ rotation.T
    return tensor


def calculate_pcs(
    structure: struc.AtomArray,
    metal_position: Sequence[float],
    delta_chi_ax: float,
    delta_chi_rh: float = 0.0,
    euler_angles: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    atom_names: Sequence[str] = ("H", "N"),
) -> Dict[str, Dict[int, Dict[str, float]]]:
    """
    Calculate pseudocontact shifts from a paramagnetic centre.

    Uses the point-dipole approximation, in which the unpaired electron is
    treated as a magnetic dipole at ``metal_position``. The approximation is
    good for nuclei more than a few Angstrom from the centre. Closer in,
    contact shifts and the spread of the electron over the ligands dominate,
    and the PCS alone does not describe the observed shift.

    Parameters
    ----------
    structure : struc.AtomArray
        The structure, with coordinates in Angstrom.
    metal_position : Sequence[float]
        Coordinates of the paramagnetic centre (x, y, z), in Angstrom, in the
        same frame as ``structure``.
    delta_chi_ax : float
        Axial component of the magnetic susceptibility anisotropy tensor,
        ``chi_zz - (chi_xx + chi_yy) / 2``, in units of 10^-32 m^3 (SI
        volume susceptibility). Typical lanthanide values are 1 to 50.
    delta_chi_rh : float, optional
        Rhombic component, ``chi_xx - chi_yy``, in units of 10^-32 m^3.
        Default 0 (axially symmetric).
    euler_angles : Tuple[float, float, float], optional
        Orientation of the tensor's principal axes in the structure's frame,
        as ZYZ Euler angles ``(alpha, beta, gamma)`` in degrees: the rotation
        ``Rz(alpha) @ Ry(beta) @ Rz(gamma)`` has the principal x, y and z axes
        as its columns. This is the convention of
        :attr:`synth_nmr.rdc.AlignmentTensorFit.euler_angles`. Default
        ``(0, 0, 0)`` places the principal axes along the coordinate axes.
    atom_names : Sequence[str], optional
        Names of the atoms to report. Default ``("H", "N")``, the backbone
        amide nuclei observed in an HSQC. The PCS depends only on a nucleus's
        position, not on its type, so any atom can be included.

    Returns
    -------
    Dict[str, Dict[int, Dict[str, float]]]
        PCS in ppm, as ``{chain_id: {res_id: {atom_name: pcs}}}``, the layout
        of :func:`synth_nmr.predict_chemical_shifts`. The sign convention is
        ``PCS = shift(paramagnetic) - shift(diamagnetic)``, so a positive
        ``delta_chi_ax`` gives positive shifts along the principal z axis and
        negative shifts in the equatorial plane.

    Raises
    ------
    TypeError
        If ``structure`` is not an AtomArray.
    ValueError
        If ``metal_position`` is not three finite numbers, or a tensor
        component or Euler angle is not a finite number.
    """
    # 1. Input Validation
    if not isinstance(structure, struc.AtomArray):
        raise TypeError("Input 'structure' must be a biotite.structure.AtomArray.")
    try:
        metal = np.asarray(metal_position, dtype=float)
    except (TypeError, ValueError):
        metal = np.full(1, np.nan)
    if metal.shape != (3,) or not np.all(np.isfinite(metal)):
        raise ValueError("'metal_position' must be three finite coordinates (x, y, z) in Angstrom.")
    for name, value in (("delta_chi_ax", delta_chi_ax), ("delta_chi_rh", delta_chi_rh)):
        if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
            raise ValueError(f"'{name}' must be a number in units of 10^-32 m^3.")
        if not np.isfinite(value):
            raise ValueError(f"'{name}' must be finite.")
    try:
        angles = np.asarray(euler_angles, dtype=float)
    except (TypeError, ValueError):
        angles = np.full(1, np.nan)
    if angles.shape != (3,) or not np.all(np.isfinite(angles)):
        raise ValueError(
            "'euler_angles' must be three finite angles (alpha, beta, gamma) in degrees."
        )

    # Build the mask from equality tests rather than np.isin, whose declared
    # return type does not match biotite's indexing signature under the stubs
    # of some NumPy versions (mypy rejects it with NumPy 2.2).
    mask = np.zeros(structure.array_length(), dtype=bool)
    for name in atom_names:
        mask |= structure.atom_name == name
    selected = structure[mask]
    if selected.array_length() == 0:
        logger.warning(f"No atoms named {tuple(atom_names)} in the structure. Returning no PCS.")
        return {}

    # EDUCATIONAL NOTE - The PCS Equation:
    # ====================================
    # The dipolar field of the anisotropic electron moment shifts a nucleus at
    # vector r from the metal (distance r, polar angles theta and phi in the
    # tensor's principal axis system) by
    #
    #   PCS = 1 / (12 pi r^3) * [ dchi_ax (3 cos^2 theta - 1)
    #                             + 3/2 dchi_rh sin^2 theta cos 2 phi ]
    #
    # (Bertini, Luchinat & Parigi, Prog. Nucl. Magn. Reson. Spectrosc. 2002).
    # With Delta-chi in m^3 and r in m the result is dimensionless; times
    # 10^6 it is in ppm.
    #
    # It has the same angular form as the RDC equation in rdc.py, because
    # both are a traceless tensor projected onto a direction. As there, the
    # angular form is equivalent to a compact tensor product, which needs no
    # angles and so has no special cases at the poles:
    #
    #   PCS = (r^T . dchi . r) / (4 pi r^5)
    #
    # Expanding r^T dchi r with the diagonal tensor of _delta_chi_tensor and
    # x^2 + y^2 + z^2 = r^2 recovers the angular form above.
    #
    # Two features make PCS so useful. The 1/r^3 decay is slow, so the
    # effect reaches far across a protein. And the angular term changes sign
    # at the "magic angle" (54.7 degrees from the z axis), so the shifts form
    # positive and negative lobes whose shape fixes where the metal sits.
    tensor = _delta_chi_tensor(delta_chi_ax, delta_chi_rh, angles)
    vectors = (selected.coord.astype(float) - metal) * _ANGSTROM
    distances = np.linalg.norm(vectors, axis=1)

    # A nucleus at the metal itself has no defined PCS (r = 0 diverges).
    at_metal = distances == 0
    if np.any(at_metal):
        logger.warning(
            f"{int(at_metal.sum())} atom(s) sit exactly at the metal position and have no PCS."
        )

    # Row-wise r^T . dchi . r, computed for every atom at once.
    projections = np.einsum("ij,jk,ik->i", vectors, tensor, vectors)
    with np.errstate(divide="ignore", invalid="ignore"):
        pcs_ppm = 1e6 * projections / (4 * np.pi * distances**5)

    # 2. Assemble the nested result
    result: Dict[str, Dict[int, Dict[str, float]]] = {}
    for atom, value, skip in zip(selected, pcs_ppm, at_metal):
        if skip:
            continue
        chain = result.setdefault(str(atom.chain_id), {})
        chain.setdefault(int(atom.res_id), {})[str(atom.atom_name)] = float(value)

    logger.info(
        f"Calculated PCS for {sum(len(r) for c in result.values() for r in c.values())} atoms "
        f"(dchi_ax={delta_chi_ax}, dchi_rh={delta_chi_rh} x 10^-32 m^3)."
    )
    return result
