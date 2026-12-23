"""Residual Dipolar Couplings (RDC) calculation module."""

# EDUCATIONAL NOTE - Introduction to RDCs:
# ==========================================
# Residual Dipolar Couplings (RDCs) are a powerful NMR observable for determining the
# structure and dynamics of biomolecules.
#
# 1. What are they?
#    In solution, molecules tumble rapidly, averaging out the through-space dipolar
#    couplings between nuclear spins to zero. However, if the solution is "anisotropic"
#    (e.g., by adding rod-shaped liquid crystals), molecules will have a slight preference
#    for a particular orientation. This incomplete averaging results in a small, measurable
#    "residual" dipolar coupling.
#
# 2. Why are they useful?
#    The magnitude of the RDC for a pair of atoms (like a backbone N-H) depends on the
#    angle of the vector between them with respect to a global "alignment tensor" that
#    describes the average orientation of the molecule.
#
#    RDC ~ < 3*cos^2(theta) - 1 >
#
#    Where 'theta' is the angle between the N-H vector and the main axis of alignment.
#    This provides long-range orientational information, which is a powerful restraint
#    for structure determination, complementary to short-range NOEs.

import logging
from dataclasses import dataclass
from typing import Dict, Mapping, SupportsFloat, Tuple

import biotite.structure as struc
import numpy as np

logger = logging.getLogger(__name__)


def calculate_rdcs(structure: struc.AtomArray, Da: float, R: float) -> Dict[int, float]:
    """
    Calculates Residual Dipolar Couplings (RDCs) for backbone N-H vectors.

    This function assumes that the principal axis system (PAS) of the alignment
    tensor is aligned with the Cartesian coordinate axes (x, y, z) of the
    provided structure. The z-axis is assumed to be the principal axis.

    Parameters
    ----------
    structure : struc.AtomArray
        The protein structure (or a single residue) for which to calculate RDCs.
        Must contain backbone 'N' and 'H' atoms.
    Da : float
        The axial component of the alignment tensor in Hz. It defines the
        magnitude of the alignment. Must be a non-zero float.
    R : float
        The rhombicity of the alignment tensor (dimensionless, 0 <= R <= 2/3).
        It describes the deviation from axial symmetry.

    Returns
    -------
    Dict[int, float]
        A dictionary mapping each residue ID to its calculated N-H RDC value in Hz.

    Raises:
        TypeError: If input types are incorrect.
        ValueError: If input values (Da, R, or empty structure) are invalid.
    """
    # EDUCATIONAL NOTE - The Alignment Tensor:
    # ========================================
    # The alignment tensor (A) describes the average orientation of the molecule.
    # In its own Principal Axis System (PAS), it is diagonal:
    #      | Azz 0  0 |
    #  A = | 0  Ayy 0 |
    #      | 0  0  Axx|
    #
    # We use two parameters to describe it:
    # 1. Da (Axial component) = Azz
    # 2. R (Rhombicity) = (Axx - Ayy) / Azz
    #
    # The RDC for a vector 'v' depends on its orientation (theta, phi) in this PAS.

    # 1. Input Validation
    if not isinstance(structure, struc.AtomArray):
        raise TypeError("Input 'structure' must be a biotite.structure.AtomArray.")
    if structure.array_length() == 0:
        logger.warning("Input 'structure' is empty. Returning no RDCs.")
        return {}
    if not isinstance(Da, (int, float)):
        raise ValueError("Parameter 'Da' must be a numeric value.")
    if Da == 0:
        logger.warning("Parameter 'Da' is zero. All RDCs will be zero.")
    if not isinstance(R, (int, float)) or not (0 <= R <= 2 / 3):
        raise ValueError("Parameter 'R' must be a numeric value between 0 and 2/3 (inclusive).")

    logger.info(f"Starting RDC calculation with Da={Da:.2f} Hz, R={R:.3f}.")

    try:
        rdcs = {}

        # For efficiency, create a filter for backbone amide nitrogens and hydrogens
        n_atoms = structure[structure.atom_name == "N"]
        h_atoms = structure[structure.atom_name == "H"]

        if n_atoms.array_length() == 0 or h_atoms.array_length() == 0:
            logger.warning("Structure lacks backbone 'N' or 'H' atoms. Cannot calculate RDCs.")
            return {}

        # Create a lookup map from residue ID to the coordinate of its amide hydrogen
        h_coord_map = {h.res_id: h.coord for h in h_atoms}

        logger.debug(
            f"Found {n_atoms.array_length()} N atoms and {h_atoms.array_length()} H atoms."
        )

        # Iterate over each backbone nitrogen in the structure
        for n_atom in n_atoms:
            res_id = n_atom.res_id

            # Proline residues do not have a backbone amide proton, so they have no N-H RDC.
            if n_atom.res_name == "PRO":
                continue

            # Find the amide hydrogen corresponding to this nitrogen's residue
            if res_id not in h_coord_map:
                logger.debug(
                    f"No corresponding backbone H found for residue {res_id}, skipping RDC calculation."
                )
                continue

            h_coord = h_coord_map[res_id]
            n_coord = n_atom.coord

            # --- Vector Calculation ---
            # Determine the vector between the Nitrogen and Hydrogen atoms
            nh_vector = h_coord - n_coord

            # Normalize the vector to get a unit vector, which simplifies angle calculations
            norm = np.linalg.norm(nh_vector)
            if norm == 0:
                logger.warning(f"Residue {res_id} has a zero-length N-H vector. Skipping.")
                continue
            unit_vector = nh_vector / norm

            # --- Angle Calculation in the PAS ---
            # x, y, z components of the unit vector correspond to the cosines of the
            # angles the vector makes with the x, y, and z axes.
            x, y, z = unit_vector

            # 'theta' is the polar angle with respect to the Z-axis (the principal axis).
            # cos(theta) is simply the z-component of the unit vector.
            cos_theta = z

            # sin^2(theta) is needed for the rhombic part of the equation.
            # We use sin^2 = 1 - cos^2 to avoid an expensive sqrt() operation.
            sin_theta_sq = 1 - cos_theta**2

            # 'phi' is the azimuthal angle in the X-Y plane.
            # The RDC equation requires cos(2*phi).
            # cos(phi) = x / sin(theta)
            # sin(phi) = y / sin(theta)
            # Using the double angle identity: cos(2*phi) = cos^2(phi) - sin^2(phi)
            # cos(2*phi) = (x^2 - y^2) / sin_theta_sq
            if sin_theta_sq < 1e-9:
                # When the vector is nearly aligned with the Z-axis, sin(theta) is close to 0.
                # In this case, phi is ill-defined. However, the rhombic term in the RDC
                # equation is multiplied by sin^2(theta), so the whole term becomes zero.
                # We can set cos_2phi to any value (e.g., 1.0) as it will be nullified.
                cos_2phi = 1.0
            else:
                cos_2phi = (x * x - y * y) / sin_theta_sq

            # --- The RDC Equation ---
            # The full formula for the RDC value is:
            # D(theta, phi) = Da * [ (3*cos^2(theta) - 1) + (3/2) * R * sin^2(theta) * cos(2*phi) ]
            axial_term = 3 * cos_theta**2 - 1
            rhombic_term = 1.5 * R * sin_theta_sq * cos_2phi

            rdc_val = Da * (axial_term + rhombic_term)

            rdcs[res_id] = round(rdc_val, 2)

        if not rdcs and len(n_atoms) > 0:
            logger.warning(
                "No RDCs were calculated. Ensure the structure contains backbone N and corresponding H atoms."
            )
        elif rdcs:
            logger.info(f"Successfully calculated {len(rdcs)} RDCs.")

        return rdcs

    except Exception as e:
        logger.error(f"An unexpected error occurred during RDC calculation: {e}", exc_info=True)
        raise


# EDUCATIONAL NOTE - The Inverse Problem:
# =======================================
# calculate_rdcs() runs "forwards": it assumes an alignment tensor and predicts
# couplings. An experimentalist faces the opposite situation. They have measured
# a set of RDCs and have a structure, and they want the alignment tensor that best
# explains the measurements. How well the best tensor fits is itself a test of the
# structure: a wrong fold cannot be made to agree with the data by any tensor.
#
# The key observation (Losonczi et al., J. Magn. Reson. 1999) is that, although
# the RDC depends non-linearly on the tensor's orientation and shape, it is
# LINEAR in the elements of the tensor written in the molecule's own frame:
#
#     D = v^T A v      where v = (x, y, z) is the unit bond vector
#
# A is a symmetric, traceless 3x3 matrix (traceless because the isotropic part
# averages to zero), so it has only five independent elements. Expanding v^T A v
# and using Azz = -Axx - Ayy gives one linear equation per measured RDC:
#
#     D = Axx (x^2 - z^2) + Ayy (y^2 - z^2) + 2 Axy xy + 2 Axz xz + 2 Ayz yz
#
# With five or more RDCs this is an ordinary linear least-squares problem, solved
# here by singular value decomposition (numpy.linalg.lstsq). No starting guess
# and no iterative optimiser are needed, and the answer is the global optimum.

#: Names of the five independent tensor elements, in the column order of the
#: design matrix built by :func:`_design_matrix`.
TENSOR_ELEMENT_NAMES: Tuple[str, ...] = ("Axx", "Ayy", "Axy", "Axz", "Ayz")

# Relative singular-value cutoff below which the bond vectors are treated as not
# constraining all five elements. It is far above float64 round-off (~1e-16), so
# exactly degenerate geometry is caught, and far below the conditioning of any
# real protein, so a merely poorly conditioned set is fitted and reported.
_RANK_TOLERANCE = 1e-8


@dataclass(frozen=True)
class AlignmentTensorFit:
    """
    The result of fitting an alignment tensor to measured RDCs.

    All tensor quantities are in Hz and use the same convention as
    :func:`calculate_rdcs`, so ``calculate_rdcs(structure, fit.Da, fit.R)``
    reproduces ``fit.back_calculated`` once the structure is rotated into the
    principal axis system (see ``rotation``).

    Attributes
    ----------
    tensor : np.ndarray
        The fitted 3x3 symmetric, traceless alignment tensor in the structure's
        own coordinate frame. It is the Saupe order matrix scaled by the
        dipolar coupling constant of the bond, which is why it carries units of
        Hz and why fitting needs no bond length or gyromagnetic ratios.
    elements : Dict[str, float]
        The five independent elements of ``tensor``, keyed by
        :data:`TENSOR_ELEMENT_NAMES`.
    Da : float
        Axial component, ``Azz / 2`` in the principal axis system. Its sign is
        meaningful: it follows the sign of the largest principal value. The
        one exception is a maximally rhombic tensor (``R == 2/3``), whose y
        and z principal values are equal and opposite: ``(Da, z)`` and
        ``(-Da, y)`` then describe the same tensor, and either sign may be
        returned.
    R : float
        Rhombicity, ``(Axx - Ayy) / (3 Da)``, between 0 (axially symmetric) and
        2/3 (maximally rhombic).
    principal_values : np.ndarray
        ``(Axx, Ayy, Azz)`` in the principal axis system, ordered so that
        ``|Axx| <= |Ayy| <= |Azz|``. They sum to zero.
    rotation : np.ndarray
        A proper rotation matrix (determinant +1) whose columns are the
        principal x, y and z axes expressed in the structure's frame, so
        ``tensor == rotation @ diag(principal_values) @ rotation.T`` and a
        coordinate ``c`` maps into the principal axis system as
        ``rotation.T @ c``.
    euler_angles : Tuple[float, float, float]
        ``(alpha, beta, gamma)`` in degrees, in the ZYZ convention, with
        ``rotation == Rz(alpha) @ Ry(beta) @ Rz(gamma)``. Because an axis and
        its negative describe the same tensor, four sets of angles are equally
        valid; this is one of them. When the tensor is axially symmetric
        (``R == 0``) the x and y axes, and so ``gamma``, are undefined.
    q_factor : float
        ``rms(D_exp - D_calc) / rms(D_exp)`` (Cornilescu et al., JACS 1998).
        0 is a perfect fit. As a rough guide, well-refined structures give
        Q-factors of about 0.2 or less against independent data, and values
        above about 0.4 commonly point to a poor structure, a mis-assignment
        or internal motion.
    pearson_r : float
        Pearson correlation between measured and back-calculated RDCs. NaN if
        either set has zero variance.
    rmsd : float
        Root-mean-square deviation between measured and back-calculated RDCs,
        in Hz.
    back_calculated : Dict[int, float]
        RDC predicted by the fitted tensor for every residue used in the fit.
    residues_used : Tuple[int, ...]
        Residue IDs that had both a measured RDC and an N-H vector, in order.
    condition_number : float
        Ratio of the largest to the smallest singular value of the design
        matrix. Large values (bond vectors close to one plane or one cone, as
        in a single straight helix) mean the tensor is poorly determined even
        if the Q-factor is low.
    """

    tensor: np.ndarray
    elements: Dict[str, float]
    Da: float
    R: float
    principal_values: np.ndarray
    rotation: np.ndarray
    euler_angles: Tuple[float, float, float]
    q_factor: float
    pearson_r: float
    rmsd: float
    back_calculated: Dict[int, float]
    residues_used: Tuple[int, ...]
    condition_number: float


def _nh_unit_vectors(structure: struc.AtomArray) -> Dict[int, np.ndarray]:
    """
    Return the unit backbone N->H vector of each residue, keyed by residue ID.

    Selects residues exactly as :func:`calculate_rdcs` does: prolines, residues
    without an amide H and zero-length vectors are skipped. Fitting and
    prediction must agree on this, or a round trip would not close.
    """
    n_atoms = structure[structure.atom_name == "N"]
    h_atoms = structure[structure.atom_name == "H"]
    # Amide H coordinate of each residue, looked up by residue ID.
    h_coord_map = {h.res_id: h.coord for h in h_atoms}

    vectors: Dict[int, np.ndarray] = {}
    for n_atom in n_atoms:
        # Prolines have no amide proton, so no N-H coupling.
        if n_atom.res_name == "PRO" or n_atom.res_id not in h_coord_map:
            continue
        nh_vector = np.asarray(h_coord_map[n_atom.res_id] - n_atom.coord, dtype=float)
        norm = np.linalg.norm(nh_vector)
        if norm == 0:
            continue
        # Only the direction matters: a fixed bond length is folded into the
        # tensor's Hz scale, exactly as in calculate_rdcs.
        vectors[int(n_atom.res_id)] = nh_vector / norm
    return vectors


def _design_matrix(unit_vectors: np.ndarray) -> np.ndarray:
    """
    Build the (n, 5) matrix of direction-cosine terms, one row per bond vector.

    Column order follows :data:`TENSOR_ELEMENT_NAMES`, so that
    ``design_matrix @ (Axx, Ayy, Axy, Axz, Ayz)`` gives the RDCs.
    """
    x, y, z = unit_vectors[:, 0], unit_vectors[:, 1], unit_vectors[:, 2]
    # Each column is the coefficient of one tensor element in v^T A v once
    # Azz has been eliminated with the traceless condition Azz = -Axx - Ayy.
    # The off-diagonal elements appear twice in v^T A v, hence the factor 2.
    return np.column_stack([x * x - z * z, y * y - z * z, 2 * x * y, 2 * x * z, 2 * y * z])


def _tensor_from_elements(elements: np.ndarray) -> np.ndarray:
    """Assemble the symmetric, traceless 3x3 tensor from its five elements."""
    axx, ayy, axy, axz, ayz = elements
    return np.array(
        [
            [axx, axy, axz],
            [axy, ayy, ayz],
            [axz, ayz, -axx - ayy],
        ]
    )


def _rotation_from_zyz(alpha: float, beta: float, gamma: float) -> np.ndarray:
    """
    Build the rotation ``Rz(alpha) @ Ry(beta) @ Rz(gamma)`` from angles in degrees.

    The inverse of :func:`_zyz_euler_angles`. Its columns are the principal
    axes of a tensor expressed in the molecular frame, the convention of
    ``AlignmentTensorFit.rotation``.
    """

    def about_z(angle: float) -> np.ndarray:
        c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

    def about_y(angle: float) -> np.ndarray:
        c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])

    rotation: np.ndarray = about_z(alpha) @ about_y(beta) @ about_z(gamma)
    return rotation


def _zyz_euler_angles(rotation: np.ndarray) -> Tuple[float, float, float]:
    """
    Decompose a proper rotation into ZYZ Euler angles, in degrees.

    Returns ``(alpha, beta, gamma)`` with ``rotation == Rz(alpha) Ry(beta)
    Rz(gamma)``. When ``beta`` is 0 or 180 degrees only ``alpha +/- gamma`` is
    defined (gimbal lock), and ``gamma`` is set to 0.
    """
    # EDUCATIONAL NOTE - ZYZ Euler Angles:
    # ====================================
    # Multiplying out Rz(a) Ry(b) Rz(g) gives a matrix whose bottom-right
    # element is cos(b), whose last column is (cos a sin b, sin a sin b, cos b)
    # and whose last row is (-sin b cos g, sin b sin g, cos b). Reading those
    # entries back recovers the three angles.
    beta = float(np.arccos(np.clip(rotation[2, 2], -1.0, 1.0)))
    if np.sin(beta) > 1e-9:
        alpha = float(np.arctan2(rotation[1, 2], rotation[0, 2]))
        gamma = float(np.arctan2(rotation[2, 1], -rotation[2, 0]))
    elif rotation[2, 2] > 0:
        # beta = 0: the matrix is a single rotation about z by alpha + gamma.
        alpha = float(np.arctan2(rotation[1, 0], rotation[0, 0]))
        gamma = 0.0
    else:
        # beta = 180 degrees: the top-left block is minus a rotation by alpha - gamma.
        alpha = float(np.arctan2(-rotation[1, 0], -rotation[0, 0]))
        gamma = 0.0
    return (float(np.degrees(alpha)), float(np.degrees(beta)), float(np.degrees(gamma)))


def fit_alignment_tensor(
    structure: struc.AtomArray,
    experimental_rdcs: Mapping[int, SupportsFloat],
) -> AlignmentTensorFit:
    """
    Fit the alignment tensor that best explains a set of measured N-H RDCs.

    This is the inverse of :func:`calculate_rdcs`. The five independent
    elements of the tensor are found by linear least squares (SVD), which needs
    no initial guess and returns the global optimum. The tensor is then
    diagonalised to give ``Da``, ``R`` and the orientation of its principal
    axes in the structure's frame.

    Parameters
    ----------
    structure : struc.AtomArray
        The structure to fit against. Must contain backbone 'N' and 'H' atoms.
        Residues are selected as in :func:`calculate_rdcs` (prolines and
        residues without an amide H are skipped).
    experimental_rdcs : Mapping[int, SupportsFloat]
        Measured N-H RDCs in Hz, keyed by residue ID. Residues absent from the
        structure, or without an N-H vector, are ignored with a warning.

    Returns
    -------
    AlignmentTensorFit
        The fitted tensor, its derived parameters, and the quality of the fit.

    Raises
    ------
    TypeError
        If ``structure`` is not an AtomArray or ``experimental_rdcs`` is not a
        mapping.
    ValueError
        If an RDC value is not a finite number, if fewer than five RDCs can be
        matched to N-H vectors, or if the matched vectors do not constrain all
        five tensor elements (for example, all parallel).
    """
    # 1. Input Validation
    if not isinstance(structure, struc.AtomArray):
        raise TypeError("Input 'structure' must be a biotite.structure.AtomArray.")
    if not isinstance(experimental_rdcs, Mapping):
        raise TypeError("'experimental_rdcs' must be a mapping of residue ID to RDC in Hz.")
    for res_id, value in experimental_rdcs.items():
        if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
            raise ValueError(f"RDC for residue {res_id} must be numeric, got {value!r}.")
        if not np.isfinite(value):
            raise ValueError(f"RDC for residue {res_id} is not finite ({value}).")

    # 2. Match measurements to bond vectors
    vectors = _nh_unit_vectors(structure)
    residues_used = tuple(r for r in experimental_rdcs if r in vectors)
    unmatched = len(experimental_rdcs) - len(residues_used)
    if unmatched:
        logger.warning(
            f"{unmatched} measured RDC(s) have no N-H vector in the structure and were ignored."
        )

    # EDUCATIONAL NOTE - Why At Least Five RDCs:
    # ==========================================
    # Five unknowns need at least five independent equations. With exactly five
    # the tensor fits any data perfectly (Q = 0), which says nothing about the
    # structure; in practice one wants several times more RDCs than parameters.
    if len(residues_used) < 5:
        raise ValueError(
            f"Fitting an alignment tensor needs at least 5 RDCs matched to N-H vectors "
            f"(5 independent tensor elements); got {len(residues_used)}."
        )

    unit_vectors = np.array([vectors[r] for r in residues_used])
    measured = np.array([float(experimental_rdcs[r]) for r in residues_used])

    # 3. Solve the linear system by SVD
    design = _design_matrix(unit_vectors)
    solution, _, _, singular_values = np.linalg.lstsq(design, measured, rcond=None)

    # For a rank-deficient system lstsq quietly returns the minimum-norm
    # solution rather than failing, so the rank must be checked explicitly.
    # The tolerance is relative, so it does not depend on the size of the RDCs.
    if singular_values[-1] <= _RANK_TOLERANCE * singular_values[0]:
        raise ValueError(
            "The N-H vectors do not constrain all five tensor elements (the design "
            "matrix is rank-deficient). This happens when every vector is parallel, "
            "or all lie in one plane or on one cone; RDCs from such a set cannot "
            "determine the tensor."
        )
    condition_number = float(singular_values[0] / singular_values[-1])

    # 4. Diagonalise to find the principal axis system
    tensor = _tensor_from_elements(solution)
    eigenvalues, eigenvectors = np.linalg.eigh(tensor)
    # Standard convention: order axes by magnitude, |Axx| <= |Ayy| <= |Azz|.
    order = np.argsort(np.abs(eigenvalues))
    principal_values = eigenvalues[order]
    rotation = eigenvectors[:, order]
    # Eigenvectors are only defined up to sign; flip z if needed so the axes
    # form a right-handed frame and the matrix is a proper rotation.
    if np.linalg.det(rotation) < 0:
        rotation[:, 2] = -rotation[:, 2]

    # EDUCATIONAL NOTE - From Principal Values to Da and R:
    # =====================================================
    # Expanding the forward equation of calculate_rdcs with x^2 + y^2 + z^2 = 1
    # shows that its tensor, in the principal axis system, is
    #     Azz = 2 Da,  Axx = -Da (1 - 3R/2),  Ayy = -Da (1 + 3R/2)
    # so Da = Azz / 2 and R = (Axx - Ayy) / (3 Da). The magnitude ordering
    # above guarantees 0 <= R <= 2/3; clipping only removes round-off.
    axx, ayy, azz = (float(v) for v in principal_values)
    da = azz / 2
    rhombicity = float(np.clip((axx - ayy) / (3 * da), 0.0, 2 / 3)) if da != 0 else 0.0

    # 5. Goodness of fit
    predicted = design @ solution
    residuals = measured - predicted
    rmsd = float(np.sqrt(np.mean(residuals**2)))
    rms_measured = float(np.sqrt(np.mean(measured**2)))
    q_factor = rmsd / rms_measured if rms_measured > 0 else float("nan")
    if np.std(measured) > 0 and np.std(predicted) > 0:
        pearson_r = float(np.corrcoef(measured, predicted)[0, 1])
    else:
        pearson_r = float("nan")

    logger.info(
        f"Fitted alignment tensor to {len(residues_used)} RDCs: Da={da:.2f} Hz, "
        f"R={rhombicity:.3f}, Q={q_factor:.3f}, condition number={condition_number:.1f}."
    )

    return AlignmentTensorFit(
        tensor=tensor,
        elements={name: float(v) for name, v in zip(TENSOR_ELEMENT_NAMES, solution)},
        Da=da,
        R=rhombicity,
        principal_values=principal_values,
        rotation=rotation,
        euler_angles=_zyz_euler_angles(rotation),
        q_factor=q_factor,
        pearson_r=pearson_r,
        rmsd=rmsd,
        back_calculated={r: float(p) for r, p in zip(residues_used, predicted)},
        residues_used=residues_used,
        condition_number=condition_number,
    )
