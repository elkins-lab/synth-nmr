"""Non-amino-acid residues must not shift features against the residues they describe.

`build_residue_features` and `build_graph_data` both call `filter_amino_acids`
before taking residue starts, so anything that consumes their output has to
index it with the ordinal of the *filtered* structure. Indexing with the raw
structure's ordinal breaks as soon as a water, ligand, ion or rejected modified
residue stands before a protein residue, which is the ordinary shape of a PDB
file. See https://github.com/elkins-lab/synth-nmr/issues/41.
"""

import importlib.util
import os
import sys
from typing import Any, Sequence

import biotite.structure as struc
import numpy as np
import pytest

from synth_nmr.neural_shifts import build_residue_features

HAS_TORCH = importlib.util.find_spec("torch") is not None
needs_torch = pytest.mark.skipif(not HAS_TORCH, reason="torch not installed")

DATA = os.path.join(os.path.dirname(__file__), "data")


def _hetero(
    res_id: int,
    res_name: str = "HOH",
    atom_name: str = "O",
    element: str = "O",
    chain_id: str = "A",
) -> struc.Atom:
    """A residue that filter_amino_acids rejects."""
    return struc.Atom(
        coord=[0.0, 0.0, float(res_id)],
        atom_name=atom_name,
        element=element,
        res_id=res_id,
        res_name=res_name,
        chain_id=chain_id,
        hetero=True,
    )


def _protein() -> struc.AtomArray:
    """The amino acids of the bundled test structure."""
    import biotite.structure.io as io

    structure = io.load_structure(os.path.join(DATA, "test.pdb"))
    # load_structure gives a stack for a multi-model file. These tests index
    # residues of one model, so a stack would make the layout checks
    # meaningless rather than merely ill-typed.
    assert isinstance(structure, struc.AtomArray), "test.pdb must hold a single model"
    protein: struc.AtomArray = structure[struc.filter_amino_acids(structure)]
    return protein


def _with_leading_hetero(protein: struc.AtomArray) -> struc.AtomArray:
    return struc.array([_hetero(900), *protein])


def _with_interleaved_hetero(protein: struc.AtomArray) -> struc.AtomArray:
    starts: np.ndarray = struc.get_residue_starts(protein)
    cut = starts[len(starts) // 2]
    return struc.array([*protein[:cut], _hetero(901), *protein[cut:]])


def _with_trailing_hetero(protein: struc.AtomArray) -> struc.AtomArray:
    """The layout that happened to work before the fix, so it must keep working."""
    return struc.array([*protein, _hetero(902)])


LAYOUTS = {
    "leading": _with_leading_hetero,
    "interleaved": _with_interleaved_hetero,
    "trailing": _with_trailing_hetero,
}


# --- The feature matrix itself ----------------------------------------------


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
def test_features_ignore_non_amino_acid_residues(layout: str) -> None:
    """One row per amino acid, whatever else the structure holds."""
    protein = _protein()
    reference = build_residue_features(protein)
    widened = build_residue_features(LAYOUTS[layout](protein))

    assert len(widened) == len(reference), "a hetero residue gained or lost a feature row"
    np.testing.assert_allclose(widened, reference)


# --- predict ----------------------------------------------------------------


@needs_torch
@pytest.mark.parametrize("layout", sorted(LAYOUTS))
def test_predict_is_unchanged_by_non_amino_acid_residues(layout: str) -> None:
    """Before the fix, 'leading' and 'interleaved' raised IndexError here."""
    from synth_nmr.neural_shifts import NeuralShiftPredictor

    protein = _protein()
    predictor = NeuralShiftPredictor()

    reference = predictor.predict(protein)
    result = predictor.predict(LAYOUTS[layout](protein))

    assert result == reference, (
        "a non-amino-acid residue changed the predicted shifts, so rows of the "
        "neural correction were applied to the wrong residues"
    )


@needs_torch
def test_predict_reports_a_row_count_mismatch_clearly() -> None:
    """A disagreement must fail where the cause is visible, not as an IndexError."""
    from synth_nmr.neural_shifts import NeuralShiftPredictor

    protein = _protein()
    predictor = NeuralShiftPredictor()

    # Return one row too few, as a future change to either side might.
    original = predictor.model

    class Truncating:
        def eval(self) -> None:
            pass

        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            return original(*args, **kwargs)[:-1]

    predictor.model = Truncating()
    with pytest.raises(RuntimeError, match="cannot be matched to residues"):
        predictor.predict(protein)


# --- The training dataset builder -------------------------------------------


def _build_dataset(pairs: Sequence[Any]) -> Any:
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
    try:
        from train_neural_shifts import build_dataset  # type: ignore[import-not-found]
    finally:
        sys.path.pop(0)
    return build_dataset(pairs)


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
def test_training_dataset_is_unchanged_by_non_amino_acid_residues(layout: str) -> None:
    """Before the fix the structure was dropped with only a warning."""
    protein = _protein()
    res_ids = [int(protein.res_id[s]) for s in struc.get_residue_starts(protein)]
    # One plausible experimental shift per residue, enough to be kept as a row.
    shifts = {res_id: {"CA": 55.0, "N": 120.0} for res_id in res_ids}

    X_reference, y_reference = _build_dataset([(protein, shifts)])
    X, y = _build_dataset([(LAYOUTS[layout](protein), shifts)])

    assert len(X) == len(X_reference), "a hetero residue changed how many residues were used"
    np.testing.assert_allclose(X, X_reference)
    np.testing.assert_allclose(y, y_reference)


def test_training_dataset_still_refuses_an_empty_result() -> None:
    """A structure with no usable residues is still an error, not an empty array."""
    protein = _protein()
    with pytest.raises(RuntimeError, match="No structures could be processed"):
        _build_dataset([(protein, {})])
