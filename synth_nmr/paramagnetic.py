"""Paramagnetic NMR observables: pseudocontact shifts (PCS) and PREs."""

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
# This module implements both.

import logging
from typing import Dict, Literal, Optional, Sequence, Tuple, Union

import biotite.structure as struc
import numpy as np
from synth_core.constants import (
    GAMMA_1H,
    GAMMA_13C,
    GAMMA_15N,
    REDUCED_PLANCK_CONSTANT,
    VACUUM_PERMEABILITY,
)

from .rdc import _rotation_from_zyz

logger = logging.getLogger(__name__)

#: A point in space, in Angstrom. Either a plain sequence of three numbers or
#: a NumPy array: :func:`spin_label_position` returns an array and is
#: documented as feeding :func:`calculate_pre`, so a bare ``Sequence[float]``
#: would reject this module's own output.
Coordinates = Union[Sequence[float], np.ndarray]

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
    metal_position: Coordinates,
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
    metal_position : Coordinates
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


# --- Paramagnetic relaxation enhancement (PRE) ------------------------------------

#: Bohr magneton, J/T (CODATA 2018).
BOHR_MAGNETON = 9.2740100783e-24

#: Default electron g-factor: the free-electron value to four decimals, as used
#: by Battiste & Wagner (2000). Nitroxides have g_iso close to 2.006, a 0.3%
#: difference that changes PREs by about 0.6%.
FREE_ELECTRON_G = 2.0023

# Gyromagnetic ratio (rad s^-1 T^-1) of the observed nucleus, by element. Only
# the square enters the PRE, so the negative sign of 15N does not matter.
_NUCLEAR_GAMMA = {"H": GAMMA_1H, "N": GAMMA_15N, "C": GAMMA_13C}


def spin_label_position(
    structure: struc.AtomArray,
    res_id: int,
    chain_id: Optional[str] = None,
    atom_name: str = "CB",
) -> np.ndarray:
    """
    Return the coordinates of one atom of a residue, as a spin-label position.

    A crude but common stand-in for where a spin label's unpaired electron
    sits. A nitroxide label such as MTSL, attached to a cysteine, places its
    N-O group about 6 Angstrom beyond the C-beta and moves over several
    Angstrom, so PREs predicted from C-beta are approximate, most of all for
    nuclei near the label. For better estimates, model the label explicitly
    and pass its coordinates (or an average over its conformers) to
    :func:`calculate_pre` directly.

    Parameters
    ----------
    structure : struc.AtomArray
        The structure containing the labelled residue.
    res_id : int
        Residue number of the labelled site.
    chain_id : str, optional
        Chain of the labelled site. Required only if ``res_id`` occurs in
        more than one chain.
    atom_name : str, optional
        Atom to use. Default ``"CB"``. Glycine has no C-beta, so use
        ``"CA"`` there.

    Returns
    -------
    np.ndarray
        The atom's (x, y, z) coordinates, in Angstrom.

    Raises
    ------
    ValueError
        If the residue or atom is not found, or ``res_id`` is ambiguous across
        chains and no ``chain_id`` is given.
    """
    # EDUCATIONAL NOTE - Site-Directed Spin Labelling:
    # =================================================
    # Most proteins have no unpaired electron, so one is attached. The usual
    # route is to mutate the chosen site to cysteine (after removing any
    # other exposed cysteines) and react it with a nitroxide reagent such as
    # MTSL, which forms a disulfide to the cysteine sulfur. The nitroxide's
    # N-O group carries the unpaired electron at the end of a flexible tether
    # of five rotatable bonds, which is why its position is uncertain and an
    # atom of the residue is only a stand-in for it.
    if not isinstance(structure, struc.AtomArray):
        raise TypeError("Input 'structure' must be a biotite.structure.AtomArray.")
    # Select the requested atom of the residue, narrowed to one chain if given.
    mask = (structure.res_id == res_id) & (structure.atom_name == atom_name)
    if chain_id is not None:
        mask &= structure.chain_id == chain_id
    matches = structure[mask]
    where = f"residue {res_id}" + (f" of chain {chain_id}" if chain_id is not None else "")
    if matches.array_length() == 0:
        raise ValueError(f"No atom '{atom_name}' found in {where}.")
    if matches.array_length() > 1:
        raise ValueError(
            f"Atom '{atom_name}' of {where} occurs {matches.array_length()} times; "
            "pass 'chain_id' to choose one."
        )
    return np.asarray(matches.coord[0], dtype=float)


def calculate_pre(
    structure: struc.AtomArray,
    label_position: Coordinates,
    tau_c_ns: float,
    field_mhz: float = 600.0,
    rate: Literal["gamma2", "gamma1"] = "gamma2",
    atom_names: Sequence[str] = ("H",),
    spin: float = 0.5,
    g_factor: float = FREE_ELECTRON_G,
) -> Dict[str, Dict[int, Dict[str, float]]]:
    """
    Calculate paramagnetic relaxation enhancements from an unpaired electron.

    Uses the dipolar Solomon-Bloembergen equations for an electron at
    ``label_position``. The contact term, which needs unpaired spin density at
    the nucleus, is negligible for nuclei several bonds from the label and is
    left out, as is Curie-spin relaxation, which matters only for fast-relaxing
    lanthanides at high field. The electron is treated as a point with a single
    effective correlation time; label motion is not modelled.

    Parameters
    ----------
    structure : struc.AtomArray
        The structure, with coordinates in Angstrom.
    label_position : Coordinates
        Coordinates of the unpaired electron (x, y, z), in Angstrom, in the
        same frame as ``structure``. :func:`spin_label_position` gives a
        simple estimate from a residue number.
    tau_c_ns : float
        Effective correlation time of the electron-nucleus vector, in
        nanoseconds: ``1 / tau_c = 1 / tau_r + 1 / tau_s``, where ``tau_r`` is
        the protein's rotational correlation time and ``tau_s`` the electron
        spin relaxation time. For a nitroxide ``tau_s`` (hundreds of ns) is
        much longer than ``tau_r``, so ``tau_c`` is close to ``tau_r``.
    field_mhz : float, optional
        Spectrometer field as the proton Larmor frequency, in MHz. Default
        600. The field in tesla is ``2 pi field_mhz 1e6 / gamma_H``.
    rate : {"gamma2", "gamma1"}, optional
        Which enhancement to return: the transverse ``Gamma_2`` (default,
        the one usually measured) or the longitudinal ``Gamma_1``.
    atom_names : Sequence[str], optional
        Names of the atoms to report. Default ``("H",)``, the backbone amide
        proton. The gyromagnetic ratio is taken from each atom's element, so
        only H, N and C atoms are supported.
    spin : float, optional
        Electron spin quantum number S. Default 0.5 (a nitroxide). Use 3.5
        for Gd(III) and 2.5 for Mn(II).
    g_factor : float, optional
        Electron g-factor. Default 2.0023, the free-electron value.

    Returns
    -------
    Dict[str, Dict[int, Dict[str, float]]]
        The enhancement in s^-1, as ``{chain_id: {res_id: {atom_name: rate}}}``,
        the layout of :func:`calculate_pcs`. Always positive: a paramagnetic
        centre only ever speeds up relaxation.

    Raises
    ------
    TypeError
        If ``structure`` is not an AtomArray.
    ValueError
        If ``label_position`` is not three finite numbers, ``tau_c_ns``,
        ``field_mhz``, ``spin`` or ``g_factor`` is not a positive finite
        number, ``rate`` is not recognised, or a selected atom's element is
        not H, N or C.
    """
    # 1. Input Validation
    if not isinstance(structure, struc.AtomArray):
        raise TypeError("Input 'structure' must be a biotite.structure.AtomArray.")
    try:
        label = np.asarray(label_position, dtype=float)
    except (TypeError, ValueError):
        label = np.full(1, np.nan)
    if label.shape != (3,) or not np.all(np.isfinite(label)):
        raise ValueError("'label_position' must be three finite coordinates (x, y, z) in Angstrom.")
    for name, value in (
        ("tau_c_ns", tau_c_ns),
        ("field_mhz", field_mhz),
        ("spin", spin),
        ("g_factor", g_factor),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
            raise ValueError(f"'{name}' must be a positive number.")
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"'{name}' must be a positive, finite number.")
    if rate not in ("gamma1", "gamma2"):
        raise ValueError("'rate' must be 'gamma1' or 'gamma2'.")

    mask = np.zeros(structure.array_length(), dtype=bool)
    for name in atom_names:
        mask |= structure.atom_name == name
    selected = structure[mask]
    if selected.array_length() == 0:
        logger.warning(f"No atoms named {tuple(atom_names)} in the structure. Returning no PREs.")
        return {}
    unsupported = sorted({str(e) for e in selected.element} - set(_NUCLEAR_GAMMA))
    if unsupported:
        raise ValueError(
            f"PREs need the nucleus's gyromagnetic ratio; elements {unsupported} are not "
            f"supported (only {sorted(_NUCLEAR_GAMMA)})."
        )

    # EDUCATIONAL NOTE - Solomon-Bloembergen Equations:
    # ==================================================
    # The unpaired electron's magnetic moment fluctuates as the protein
    # tumbles and the electron spin relaxes. Its dipolar coupling to a nucleus
    # at distance r then relaxes that nucleus, exactly as a second nucleus
    # would in the NOE, but far more strongly because the electron's
    # gyromagnetic ratio is about 658 times the proton's (Solomon 1955;
    # Bloembergen 1957). With the dipolar constant
    #
    #   K = (mu0 / 4 pi)^2 * gamma_I^2 * g^2 * muB^2 * S (S + 1)
    #
    # and the spectral density J(w) = tau_c / (1 + w^2 tau_c^2), the
    # enhancements of the longitudinal and transverse rates are
    #
    #   Gamma_1 = (2/15) K / r^6 * [ 3 J(w_I) + 7 J(w_S) ]
    #   Gamma_2 = (1/15) K / r^6 * [ 4 J(0) + 3 J(w_I) + 13 J(w_S) ]
    #
    # where w_I and w_S are the nuclear and electron Larmor frequencies.
    #
    # For a protein, w_S tau_c is in the thousands, so the J(w_S) terms all
    # but vanish. Gamma_2 keeps the J(0) = tau_c term, which grows with
    # molecular size and does not fall off with field; Gamma_1 has no such
    # term. That is why Gamma_2 is the PRE usually measured.
    #
    # The 1/r^6 dependence is steep: a nucleus at 10 Angstrom is relaxed 64
    # times faster than one at 20. Within about 12 Angstrom of a nitroxide
    # on a mid-sized protein, amide peaks broaden beyond detection.
    # Convert to SI: tau_c in seconds, and the field from the proton
    # frequency to tesla (w_H = gamma_H B0).
    tau_c = tau_c_ns * 1e-9
    b0 = 2 * np.pi * field_mhz * 1e6 / GAMMA_1H
    # The electron's Larmor frequency, w_S = g muB B0 / hbar, is about 658
    # times the proton's: some 2.5e12 rad/s at 600 MHz.
    omega_s = g_factor * BOHR_MAGNETON * b0 / REDUCED_PLANCK_CONSTANT
    # Each nucleus relaxes at its own Larmor frequency, w_I = |gamma_I| B0.
    gammas = np.array([_NUCLEAR_GAMMA[str(e)] for e in selected.element])
    omega_i = np.abs(gammas) * b0

    def spectral_density(omega: np.ndarray | float) -> np.ndarray:
        result: np.ndarray = tau_c / (1 + (np.asarray(omega) * tau_c) ** 2)
        return result

    k = (
        (VACUUM_PERMEABILITY / (4 * np.pi)) ** 2
        * gammas**2
        * (g_factor * BOHR_MAGNETON) ** 2
        * spin
        * (spin + 1)
    )
    # The spectral-density combinations of the two Solomon-Bloembergen rates.
    if rate == "gamma1":
        bracket = (2 / 15) * (3 * spectral_density(omega_i) + 7 * spectral_density(omega_s))
    else:
        bracket = (1 / 15) * (
            4 * tau_c + 3 * spectral_density(omega_i) + 13 * spectral_density(omega_s)
        )

    # Electron-nucleus distances in metres; only the distance matters, since
    # an isotropic electron moment has no preferred direction (unlike a PCS).
    distances = np.linalg.norm(selected.coord.astype(float) - label, axis=1) * _ANGSTROM
    # A nucleus at the electron itself has no defined PRE (1/r^6 diverges).
    at_label = distances == 0
    if np.any(at_label):
        logger.warning(
            f"{int(at_label.sum())} atom(s) sit exactly at the label position and have no PRE."
        )
    with np.errstate(divide="ignore"):
        rates = k * bracket / distances**6

    # 2. Assemble the nested result
    result: Dict[str, Dict[int, Dict[str, float]]] = {}
    for atom, value, skip in zip(selected, rates, at_label):
        if skip:
            continue
        chain = result.setdefault(str(atom.chain_id), {})
        chain.setdefault(int(atom.res_id), {})[str(atom.atom_name)] = float(value)

    logger.info(
        f"Calculated {rate} for {sum(len(r) for c in result.values() for r in c.values())} atoms "
        f"(tau_c={tau_c_ns} ns, field={field_mhz} MHz, S={spin})."
    )
    return result
