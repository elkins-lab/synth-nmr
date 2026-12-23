"""Offline tests for scripts/benchmark_bmrb.py (no network access)."""

import importlib.util
import math
import sys
from pathlib import Path
from typing import Any

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_bmrb.py"
_spec = importlib.util.spec_from_file_location("benchmark_bmrb", _SCRIPT)
assert _spec is not None and _spec.loader is not None
bench = importlib.util.module_from_spec(_spec)
sys.modules["benchmark_bmrb"] = bench  # dataclasses resolve annotations via sys.modules
_spec.loader.exec_module(bench)

STAR = """\
data_test
save_shifts
   loop_
      _Atom_chem_shift.ID
      _Atom_chem_shift.Entity_ID
      _Atom_chem_shift.Seq_ID
      _Atom_chem_shift.Comp_ID
      _Atom_chem_shift.Atom_ID
      _Atom_chem_shift.Val
      _Atom_chem_shift.Assigned_chem_shift_list_ID

      1 1 1 MET N   38.9  1
      2 1 2 GLY HA2 3.90  1
      3 1 2 GLY HA3 4.10  1
      4 1 2 GLY CA  45.0  1
      5 1 2 GLY CG  99.0  1
      6 1 3 ALA CA  52.0  2
      7 2 3 ALA CA  70.0  1
      8 1 3 ALA "CB" 19.0 1
   stop_
save_
"""


def test_parse_uses_first_list_first_entity_and_averages_glycine(tmp_path: Any) -> None:
    path = tmp_path / "entry.str"
    path.write_text(STAR)
    exp = bench.parse_nmrstar_shifts(path)

    assert exp.shift_list_id == "1"
    assert exp.shifts[1] == {"N": 38.9}
    assert exp.shifts[2] == {"HA": pytest.approx(4.0), "CA": 45.0}  # CG ignored
    # list 2 and entity 2 are skipped; the quoted atom name is still read
    assert exp.shifts[3] == {"CB": 19.0}
    assert exp.residues == {1: "MET", 2: "GLY", 3: "ALA"}


def test_map_residues_handles_numbering_offset() -> None:
    bmrb = {1: "MET", 2: "GLN", 3: "ILE", 4: "PHE", 5: "VAL"}
    pdb = [(101, "MET"), (102, "GLN"), (103, "ILE"), (104, "PHE"), (105, "VAL")]
    mapping, identity = bench.map_residues(bmrb, pdb)
    assert mapping == {1: 101, 2: 102, 3: 103, 4: 104, 5: 105}
    assert identity == 1.0


def test_map_residues_flags_unrelated_proteins() -> None:
    bmrb = {i + 1: r for i, r in enumerate(["MET", "GLN", "ILE", "PHE", "VAL", "LYS", "THR"])}
    pdb = [(i + 1, r) for i, r in enumerate(["ALA", "GLY", "SER", "TRP", "ASP", "GLU", "PRO"])]
    _, identity = bench.map_residues(bmrb, pdb)
    assert identity < bench.MIN_IDENTITY


def test_summarize_metrics() -> None:
    m = bench.summarize([(1.0, 2.0), (2.0, 2.0), (3.0, 5.0)])
    assert m["n"] == 3
    assert m["rmse"] == pytest.approx(math.sqrt(5 / 3))
    assert m["mae"] == pytest.approx(1.0)
    assert m["bias"] == pytest.approx(1.0)
    assert -1.0 <= m["r"] <= 1.0
    assert bench.summarize([])["n"] == 0


def test_default_pairs_are_well_formed() -> None:
    """Each entry is (PDB_ID, chain, BMRB_ID, name), as load_pairs expects."""
    assert bench.DEFAULT_PAIRS
    for pdb_id, chain, bmrb_id, name in bench.DEFAULT_PAIRS:
        assert len(pdb_id) == 4 and pdb_id.isupper(), pdb_id
        assert chain and isinstance(chain, str), pdb_id
        assert isinstance(bmrb_id, int) and bmrb_id > 0, pdb_id
        assert name and isinstance(name, str), pdb_id


def test_default_pairs_have_no_duplicates() -> None:
    """A protein counted twice is weighted twice in the overall figures."""
    pdb_ids = [pdb_id for pdb_id, _, _, _ in bench.DEFAULT_PAIRS]
    bmrb_ids = [bmrb_id for _, _, bmrb_id, _ in bench.DEFAULT_PAIRS]
    assert len(pdb_ids) == len(set(pdb_ids)), "duplicate PDB entry"
    assert len(bmrb_ids) == len(set(bmrb_ids)), "duplicate BMRB entry"


def _metrics(**biases: float) -> dict:
    """Per-nucleus summarize()-shaped metrics carrying only the biases."""
    return {n: {"n": 100, "rmse": 1.0, "mae": 1.0, "bias": b, "r": 0.9} for n, b in biases.items()}


def test_suspect_referencing_accepts_a_sound_entry() -> None:
    """Ubiquitin's real biases: every nucleus within a fraction of a ppm."""
    assert bench.suspect_referencing(_metrics(N=0.20, H=-0.01, CA=-0.36, CB=0.47, C=-0.08)) is None


def test_suspect_referencing_catches_a_shifted_carbon_channel() -> None:
    """The O. iheyensis beta-lactamase entry rejected from the first batch.

    These are its measured biases (bmr18373): the carbons are displaced by
    3-4 ppm while N and H sit at zero, which is what a referencing error looks
    like and what identity and coverage both fail to notice.
    """
    message = bench.suspect_referencing(_metrics(N=0.01, H=0.05, CA=3.10, CB=4.31))
    assert message is not None
    assert "CA +3.10" in message and "CB +4.31" in message


def test_suspect_referencing_ignores_disagreeing_carbons() -> None:
    """Carbons pushed opposite ways are not an offset, so do not say they are."""
    assert bench.suspect_referencing(_metrics(CA=2.5, CB=-2.5)) is None


def test_suspect_referencing_needs_every_carbon_over_threshold() -> None:
    """One stray nucleus is not a shifted channel: CB alone must not trigger."""
    assert bench.suspect_referencing(_metrics(CA=0.3, CB=4.0)) is None


def test_suspect_referencing_handles_missing_and_empty_nuclei() -> None:
    """Entries without carbonyl shifts are common and must not crash or fire."""
    assert bench.suspect_referencing({}) is None
    assert bench.suspect_referencing({"CA": {"n": 0, "bias": float("nan")}}) is None
    assert bench.suspect_referencing(_metrics(N=5.0, H=1.0)) is None


def test_build_report_warns_about_a_mis_referenced_entry(
    caplog: Any,
) -> None:
    """The warning reaches the log during an ordinary run, not just in theory."""
    pair = bench.BenchmarkPair("3LEZ", "A", 18373, "Beta-lactamase")
    result = bench.PairResult(pair=pair, identity=1.0, coverage=1.0)
    # Predictions displaced by +3 ppm on both carbons, with no scatter.
    # Every nucleus must be present: build_report pools all of NUCLEI.
    result.values["empirical"] = {n: [] for n in bench.NUCLEI}
    result.values["empirical"]["N"] = [(120.0, 120.1), (121.0, 120.9)]
    result.values["empirical"]["CA"] = [(55.0, 58.0), (56.0, 59.0)]
    result.values["empirical"]["CB"] = [(30.0, 33.0), (31.0, 34.0)]
    with caplog.at_level("WARNING"):
        bench.build_report([result], ["empirical"])
    assert "check the referencing" in caplog.text
    assert "3LEZ" in caplog.text
