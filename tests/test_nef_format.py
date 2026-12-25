"""NEF files must parse as STAR and contain what the NEF 1.1 dictionary requires."""

from pathlib import Path
from typing import Any, Dict, List

import pynmrstar
import pytest

from synth_nmr.nef_io import (
    read_nef_restraints,
    write_nef_chemical_shifts,
    write_nef_file,
    write_nef_relaxation,
)

# Mandatory tags from mmcif_nef_v1_1.dic in github.com/NMRExchangeFormat/NEF.
FRAME_TAGS = {
    "nef_nmr_meta_data": {
        "format_name",
        "format_version",
        "program_name",
        "program_version",
        "creation_date",
        "uuid",
    },
    "nef_molecular_system": set(),
    "nef_distance_restraint_list": {"potential_type"},
    "nef_chemical_shift_list": set(),
}
LOOP_TAGS = {
    "_nef_sequence": {"index", "chain_code", "sequence_code", "residue_name"},
    "_nef_distance_restraint": {"index", "restraint_id", "weight"}
    | {
        f"{tag}_{side}"
        for tag in ("chain_code", "sequence_code", "residue_name", "atom_name")
        for side in (1, 2)
    },
    "_nef_chemical_shift": {
        "chain_code",
        "sequence_code",
        "residue_name",
        "atom_name",
        "value",
        "element",
        "isotope_number",
    },
}
SEQUENCE = "GHA"


def _restraint(res_name: str = "HIS") -> Dict[str, Any]:
    return {
        "chain_1": "A",
        "seq_1": 1,
        "res_name_1": "GLY",
        "atom_name_1": "H",
        "chain_2": "A",
        "seq_2": 2,
        "res_name_2": res_name,
        "atom_name_2": "HA",
        "distance": 3.0,
        "upper_limit": 3.5,
    }


def _write(kind: str, path: Path) -> None:
    if kind == "restraints":
        write_nef_file(str(path), SEQUENCE, [_restraint()])
    elif kind == "shifts":
        write_nef_chemical_shifts(str(path), SEQUENCE, {"A": {2: {"N": 119.0, "HA": 4.6}}})
    else:
        write_nef_relaxation(str(path), SEQUENCE, {2: {"R1": 1.5, "R2": 10.0, "NOE": 0.8}})


@pytest.mark.parametrize("kind", ["restraints", "shifts", "relaxation"])
def test_file_has_the_mandatory_nef_content(kind: str, tmp_path: Path) -> None:
    path = tmp_path / "x.nef"
    _write(kind, path)
    entry = pynmrstar.Entry.from_file(str(path))

    categories = [frame.category for frame in entry]
    assert categories[:2] == ["nef_nmr_meta_data", "nef_molecular_system"]
    for frame in entry:
        if not frame.category.startswith("nef_"):
            continue
        # A NEF saveframe is named after its category.
        assert frame.name.startswith(frame.category)
        assert FRAME_TAGS[frame.category] <= {tag[0] for tag in frame.tags}
        for loop in frame:
            assert LOOP_TAGS[loop.category] <= set(loop.tags)

    sequence = entry.get_loops_by_category("_nef_sequence")[0]
    assert sequence.get_tag(["sequence_code", "residue_name", "linking"]) == [
        ["1", "GLY", "start"],
        ["2", "HIS", "middle"],
        ["3", "ALA", "end"],
    ]


def test_only_program_specific_tags_describe_relaxation(tmp_path: Path) -> None:
    path = tmp_path / "x.nef"
    _write("relaxation", path)
    frames = list(pynmrstar.Entry.from_file(str(path)))[2:]
    assert len(frames) == 3
    assert {frame.category for frame in frames} == {"synth_nmr_relaxation_list"}


@pytest.mark.parametrize("name", ["HIS", "HID", "HIE", "HIP"])
def test_restraints_name_residues_as_the_sequence_does(name: str, tmp_path: Path) -> None:
    path = tmp_path / "x.nef"
    write_nef_file(str(path), SEQUENCE, [_restraint(name)])
    parsed: List[Dict[str, Any]] = read_nef_restraints(str(path))
    assert [r["res_2"] for r in parsed] == ["HIS"]
    assert parsed[0]["dist"] == pytest.approx(3.0)


def test_each_file_has_its_own_uuid(tmp_path: Path) -> None:
    ids = set()
    for name in ("a.nef", "b.nef"):
        write_nef_file(str(tmp_path / name), SEQUENCE, [])
        entry = pynmrstar.Entry.from_file(str(tmp_path / name))
        ids.add(entry.get_tag("_nef_nmr_meta_data.uuid")[0])
    assert len(ids) == 2
