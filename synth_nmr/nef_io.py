"""
NEF (NMR Exchange Format) I/O module for synth-nmr.
Handles writing synthetic NMR data to valid NEF files.
"""

import datetime
import logging
import uuid
from typing import Dict, List, Mapping, Union

from .data import ONE_TO_THREE_LETTER_CODE

logger = logging.getLogger(__name__)

NEF_FORMAT_VERSION = "1.1"

# NEF uses one residue name for every protonation state, so force-field names
# such as HIE become the wwPDB name. NEF describes the state in residue_variant.
_PROTONATION_NAMES = {
    "HID": "HIS",
    "HIE": "HIS",
    "HIP": "HIS",
    "CYM": "CYS",
    "CYX": "CYS",
    "ASH": "ASP",
    "GLH": "GLU",
    "LYN": "LYS",
}

# The isotope that NMR observes for each element, by mass number.
_NMR_ISOTOPES = {"H": 1, "C": 13, "N": 15, "F": 19, "P": 31}


# A sequence argument is either one chain's one-letter sequence, which is chain A,
# or a mapping of chain code to that chain's sequence.
SequenceArg = Union[str, Mapping[str, str]]


def _as_chain_sequences(sequence: SequenceArg) -> Dict[str, str]:
    """
    Return the sequence argument as a chain code to sequence mapping.

    A bare string is the single chain ``A``, which is what every caller passed
    before multi-chain output existed.
    """
    if isinstance(sequence, str):
        return {"A": sequence}
    # Chain codes can arrive as numpy strings from a parsed structure.
    chains = {str(code): str(seq) for code, seq in sequence.items()}
    # An empty mapping would leave the callers with no chain to write to, so give
    # them the same empty chain A that an empty sequence string gives.
    return chains or {"A": ""}


def _residue_name(sequence: str, sequence_code: int) -> str:
    """Return the three-letter name of a 1-based position, or UNK if out of range."""
    if 1 <= sequence_code <= len(sequence):
        return ONE_TO_THREE_LETTER_CODE.get(sequence[sequence_code - 1], "UNK")
    return "UNK"


def _nef_header(sequence: SequenceArg, system_name: str) -> str:
    """
    Return the start of a NEF file: the data block and its two required saveframes.

    EDUCATIONAL NOTE - Anatomy of a NEF file:
    =========================================
    NEF is written in NMR-STAR syntax. Every tag must sit inside a saveframe, which
    opens with ``save_<name>`` and closes with ``save_``. Two are mandatory:

    - nef_nmr_meta_data: which program wrote the file, when, and a unique ID.
    - nef_molecular_system: the residues, in a loop of _nef_sequence tags. The
      other saveframes refer to residues by the chain and sequence codes here, so
      every chain a later frame mentions must appear in this loop.

    A dot (``.``) means "no value given".
    """
    # Imported here because the package imports this module while it loads.
    from . import __version__

    created = datetime.datetime.now().isoformat()

    nc = f"data_{system_name}\n\n"

    # 1. Metadata
    nc += "save_nef_nmr_meta_data\n"
    nc += "   _nef_nmr_meta_data.sf_category nef_nmr_meta_data\n"
    nc += "   _nef_nmr_meta_data.sf_framecode nef_nmr_meta_data\n"
    nc += "   _nef_nmr_meta_data.format_name nmr_exchange_format\n"
    nc += f"   _nef_nmr_meta_data.format_version {NEF_FORMAT_VERSION}\n"
    nc += "   _nef_nmr_meta_data.program_name synth-nmr\n"
    nc += f"   _nef_nmr_meta_data.program_version {__version__}\n"
    nc += f"   _nef_nmr_meta_data.creation_date {created}\n"
    # The specification's form: program, timestamp, then a random part.
    nc += f"   _nef_nmr_meta_data.uuid synth-nmr-{created}-{uuid.uuid4().hex[:10]}\n"
    nc += "save_\n\n"

    # 2. Molecular system
    nc += "save_nef_molecular_system\n"
    nc += "   _nef_molecular_system.sf_category nef_molecular_system\n"
    nc += "   _nef_molecular_system.sf_framecode nef_molecular_system\n\n"
    nc += "   loop_\n"
    nc += "      _nef_sequence.index\n"
    nc += "      _nef_sequence.chain_code\n"
    nc += "      _nef_sequence.sequence_code\n"
    nc += "      _nef_sequence.residue_name\n"
    nc += "      _nef_sequence.linking\n"
    nc += "      _nef_sequence.residue_variant\n"
    nc += "      _nef_sequence.cis_peptide\n"

    # index counts rows across the whole loop; sequence_code restarts per chain,
    # because NEF identifies a residue by its chain and its number within it.
    index = 0
    for chain_code, chain_seq in sorted(_as_chain_sequences(sequence).items()):
        for i, char in enumerate(chain_seq, start=1):
            index += 1
            res_name = ONE_TO_THREE_LETTER_CODE.get(char, "UNK")
            # Position in the chain, which decides the terminal atoms. Each chain
            # has its own start and end: a linking of "end" is what tells a reader
            # the chain stops here rather than running into the next one.
            if len(chain_seq) == 1:
                linking = "single"
            elif i == 1:
                linking = "start"
            elif i == len(chain_seq):
                linking = "end"
            else:
                linking = "middle"
            nc += f"      {index} {chain_code} {i} {res_name} {linking} . .\n"

    nc += "   stop_\n"
    nc += "save_\n\n"
    return nc


def write_nef_file(
    filename: str,
    sequence: SequenceArg,
    restraints: List[Dict],
    system_name: str = "synth-nmr-project",
) -> None:
    """
    Write a minimal valid NEF file containing sequence and distance restraints.

    Args:
        filename: Output filepath.
        sequence: One chain's amino acid sequence (1-letter code), which is taken
            as chain A, or a {chain_code: sequence} mapping. The restraint rows
            carry their own chain codes, so a restraint between two chains needs
            the mapping, or it will refer to a chain the file never declares.
        restraints: List of restraint dicts from nmr.calculate_synthetic_noes.
        system_name: Name for the NEF saveframe.
    """
    logger.info(f"Writing NEF file to {filename}...")

    # NEF uses NMR-STAR syntax.
    # We will construct it manually to avoid dependencies, as our scope is limited.
    nc = _nef_header(sequence, system_name)

    # Distance Restraints (nef_distance_restraint_list)
    nc += "save_nef_distance_restraint_list_synthetic_noes\n"
    nc += "   _nef_distance_restraint_list.sf_category nef_distance_restraint_list\n"
    nc += "   _nef_distance_restraint_list.sf_framecode "
    nc += "nef_distance_restraint_list_synthetic_noes\n"
    # Mandatory in NEF. We give distances and limits, not an energy function.
    nc += "   _nef_distance_restraint_list.potential_type undefined\n"
    nc += "   _nef_distance_restraint_list.restraint_origin synthetic\n"
    nc += "\n"
    nc += "   loop_\n"
    nc += "      _nef_distance_restraint.index\n"
    nc += "      _nef_distance_restraint.restraint_id\n"  # ID within list
    nc += "      _nef_distance_restraint.chain_code_1\n"
    nc += "      _nef_distance_restraint.sequence_code_1\n"
    nc += "      _nef_distance_restraint.residue_name_1\n"
    nc += "      _nef_distance_restraint.atom_name_1\n"
    nc += "      _nef_distance_restraint.chain_code_2\n"
    nc += "      _nef_distance_restraint.sequence_code_2\n"
    nc += "      _nef_distance_restraint.residue_name_2\n"
    nc += "      _nef_distance_restraint.atom_name_2\n"
    nc += "      _nef_distance_restraint.target_value\n"
    nc += "      _nef_distance_restraint.upper_limit\n"
    nc += "      _nef_distance_restraint.lower_limit\n"
    nc += "      _nef_distance_restraint.weight\n"

    for i, r in enumerate(restraints):
        idx = i + 1
        # Convert atom names to NEF standard?
        # NEF usually follows IUPAC. Biotite should output IUPAC-ish.
        # Naming is tricky (HB2 vs 2HB). We output what we have.

        res_1 = _PROTONATION_NAMES.get(r["res_name_1"], r["res_name_1"])
        res_2 = _PROTONATION_NAMES.get(r["res_name_2"], r["res_name_2"])

        row = f"      {idx} {idx} "
        row += f"{r['chain_1']} {r['seq_1']} {res_1} {r['atom_name_1']} "
        row += f"{r['chain_2']} {r['seq_2']} {res_2} {r['atom_name_2']} "
        row += f"{r['distance']:.3f} {r['upper_limit']:.3f} {r.get('lower_limit', 1.8):.3f} 1.0\n"
        nc += row

    nc += "   stop_\n"
    nc += "save_\n"

    with open(filename, "w") as f:
        f.write(nc)

    logger.info(f"Successfully wrote {len(restraints)} restraints to {filename}.")


def write_nef_relaxation(
    filename: str,
    sequence: SequenceArg,
    relaxation_data: Dict[int, Dict[str, float]],
    field_freq_mhz: float = 600.0,
    system_name: str = "synth-nmr-project",
) -> None:
    """
    Append Relaxation Data (R1, R2, NOE) to a NEF file.

    Args:
        filename: Path to EXISTING or NEW NEF file. (Currently overwrites or appends?
                  Better to write all at once usually, but here we might append).
                  Actually, NEF stricture requires `data_` block. Appending is tricky.
                  For simplicity, this function assumes it's WRITING a new file solely for relaxation
                  OR the user should have called a master writer.

                  Let's make this standalone for "Relaxation Only" or refactor `write_nef_file` later.
                  For Phase 8, let's just write a new file or support "append" mode carefully.
    """
    # ... Implementation ...
    # For simplicity in this iteration, we will just support writing a NEW file
    # that contains Sequence + Relaxation.
    # (Merging with NOEs would require a unified "write_all_nef" function).

    logger.info(f"Writing NEF relaxation data to {filename}...")

    nc = _nef_header(sequence, system_name)

    # relaxation_data is keyed by residue number alone, with no chain, so these
    # rows can only belong to one chain. Name it rather than assuming "A", and
    # say so when there is more than one chain to choose from.
    chain_sequences = _as_chain_sequences(sequence)
    relax_chain, relax_seq = sorted(chain_sequences.items())[0]
    if len(chain_sequences) > 1:
        logger.warning(
            "Relaxation data carries no chain, so every rate is written as chain %s. "
            "Chains %s are not represented.",
            relax_chain,
            ", ".join(sorted(chain_sequences)[1:]),
        )

    # NEF 1.1 has no category for relaxation rates. The specification asks for
    # program-specific data to use the program's own prefix, so that other
    # software can skip it. Hence _synth_nmr_ here, not _nef_.

    # Helper to write a measurement list
    def write_list(metric_name: str, nef_name: str, unit: str) -> str:
        frame = f"synth_nmr_relaxation_list_{nef_name}_{int(field_freq_mhz)}MHz"
        block = f"save_{frame}\n"
        block += "   _synth_nmr_relaxation_list.sf_category synth_nmr_relaxation_list\n"
        block += f"   _synth_nmr_relaxation_list.sf_framecode {frame}\n"
        block += f"   _synth_nmr_relaxation_list.experiment_classification {nef_name}\n"
        block += f"   _synth_nmr_relaxation_list.measurement_unit {unit}\n"
        block += "\n"
        block += "   loop_\n"
        block += "      _synth_nmr_relaxation.index\n"
        block += "      _synth_nmr_relaxation.chain_code\n"
        block += "      _synth_nmr_relaxation.sequence_code\n"
        block += "      _synth_nmr_relaxation.residue_name\n"
        block += "      _synth_nmr_relaxation.atom_name\n"
        block += "      _synth_nmr_relaxation.value\n"
        block += "      _synth_nmr_relaxation.value_uncertainty\n"

        count = 0
        sorted_ids = sorted(relaxation_data.keys())
        for rid in sorted_ids:
            # We assume Amide N usually
            # NEF requires defining the atom. Usually N.
            # R1/R2/NOE are 15N relaxation.

            val = relaxation_data[rid].get(metric_name)
            if val is None:
                continue

            # 'rid' comes from struct.res_id in relaxation.py, and is assumed to
            # match 1..N of the chain's sequence.
            res_n = _residue_name(relax_seq, rid)

            count += 1
            # Uncertainty dummy 5%
            err = abs(val * 0.05)
            block += f"      {count} {relax_chain} {rid} {res_n} N {val:.4f} {err:.4f}\n"

        block += "   stop_\n"
        block += "save_\n\n"
        return block

    # T1 (R1 in s^-1, but NEF usually stores T1 or R1? "R1" classification exists)
    # The classification is "R1", unit "s-1".
    nc += write_list("R1", "R1", "s-1")

    # T2 (R2)
    nc += write_list("R2", "R2", "s-1")

    # NOE (Heteronuclear NOE)
    # Unit: none (dimensionless)
    nc += write_list("NOE", "Heteronuclear_NOE", "none")

    with open(filename, "w") as f:
        f.write(nc)

    logger.info(f"Wrote relaxation data to {filename}")


def write_nef_chemical_shifts(
    filename: str,
    sequence: SequenceArg,
    shift_data: Dict[str, Dict[int, Dict[str, float]]],
    system_name: str = "synth-nmr-project",
) -> None:
    """
    write a NEF file with Chemical Shift List.

    EDUCATIONAL NOTE - NEF Chemical Shift Format:
    =============================================
    The NMR Exchange Format (NEF) standardizes how chemical shifts are stored.
    Unlike older formats (like NMR-STAR 3.1), NEF simplifies the tags.

    Key Elements:
    - save_nef_chemical_shift_list_<name>: The saveframe container.
    - Loop containing:
      - chain_code / sequence_code / residue_name: Identity
      - atom_name: IUPAC name (e.g., CA, HB2)
      - value: The shift in ppm, always, so NEF has no tag for the unit.
      - element / isotope_number: The nucleus, e.g. C and 13.

    Compatibility:
    This format is native to CCPNMR Analysis V3 and supported by CYANA/XPLOR-NIH.

    Args:
        filename: Output filename
        sequence: One chain's sequence, which is taken as chain A, or a
            {chain_code: sequence} mapping. Shifts for a chain missing from the
            mapping are skipped with a warning, because its residues cannot be
            named.
        shift_data: Dict[chain -> res_id -> atom_name -> shift]
    """
    logger.info(f"Writing NEF chemical shifts to {filename}...")

    nc = _nef_header(sequence, system_name)

    # Write Chemical Shifts
    nc += "save_nef_chemical_shift_list_synthetic\n"
    nc += "   _nef_chemical_shift_list.sf_category nef_chemical_shift_list\n"
    nc += "   _nef_chemical_shift_list.sf_framecode nef_chemical_shift_list_synthetic\n\n"

    nc += "   loop_\n"
    nc += "      _nef_chemical_shift.chain_code\n"
    nc += "      _nef_chemical_shift.sequence_code\n"
    nc += "      _nef_chemical_shift.residue_name\n"
    nc += "      _nef_chemical_shift.atom_name\n"
    nc += "      _nef_chemical_shift.value\n"
    nc += "      _nef_chemical_shift.value_uncertainty\n"
    nc += "      _nef_chemical_shift.element\n"
    nc += "      _nef_chemical_shift.isotope_number\n"

    # Every chain the shifts cover, not only A. A chain with no sequence cannot
    # have its residues named, and writing it with the wrong names would be worse
    # than leaving it out, so say plainly that it is being skipped.
    chain_sequences = _as_chain_sequences(sequence)
    for chain_code in sorted(str(code) for code in shift_data):
        if chain_code not in chain_sequences:
            logger.warning(
                "No sequence given for chain %s, so its shifts are not written. "
                "Pass a {chain: sequence} mapping as `sequence` to include it.",
                chain_code,
            )
            continue

        chain_seq = chain_sequences[chain_code]
        # shift_data may be keyed by numpy strings, which str() above normalised.
        chain_shifts = next(v for k, v in shift_data.items() if str(k) == chain_code)

        for res_id in sorted(chain_shifts.keys()):
            res_name = _residue_name(chain_seq, res_id)

            atoms = chain_shifts[res_id]
            # Sort atoms for clean output (N, CA, CB, C, H, HA)
            # Custom sort order:
            order = {"N": 1, "H": 2, "CA": 3, "HA": 4, "CB": 5, "C": 6}
            sorted_atoms = sorted(atoms.keys(), key=lambda x: order.get(x, 99))

            for atom in sorted_atoms:
                val = atoms[atom]
                # The first letter of a protein atom name is its element.
                element = atom[0]
                isotope = _NMR_ISOTOPES.get(element, ".")
                # Uncertainty dummy 0.1 ppm
                nc += (
                    f"      {chain_code} {res_id} {res_name} {atom} "
                    f"{val:.3f} 0.100 {element} {isotope}\n"
                )

    nc += "   stop_\n"
    nc += "save_\n"

    with open(filename, "w") as f:
        f.write(nc)
    logger.info(f"Wrote chemical shifts to {filename}")


def read_nef_restraints(filename: str) -> List[Dict]:
    """
    Read distance restraints from a NEF file.

    Parses 'nef_distance_restraint_list' saveframes.

    Args:
        filename: Path to NEF file.

    Returns:
        List of dictionaries containing parsed restraint data:
        [{
            'chain_1': 'A', 'seq_1': 1, 'atom_1': 'H',
            'chain_2': 'A', 'seq_2': 4, 'atom_2': 'HA',
            'dist': 5.0, ...
        }, ...]
    """
    restraints = []

    # State machine for parsing
    in_restraint_saveframe = False
    in_loop = False
    headers: List[str] = []

    # Header indices mapped to keys
    col_map: Dict[str, int] = {}

    try:
        with open(filename) as f:
            lines = f.readlines()

        for line in lines:
            line = line.strip()
            if not line or line.startswith("#"):
                continue

            # Detect saveframe start
            # We relax the check to enter any saveframe, then validation happens by column headers
            if line.startswith("save_") and line != "save_":
                in_restraint_saveframe = True
                continue

            # Detect saveframe end
            if line == "save_" and in_restraint_saveframe:
                in_restraint_saveframe = False
                in_loop = False
                headers = []
                col_map = {}
                continue

            if not in_restraint_saveframe:
                continue

            # Inside restraint saveframe
            if line == "loop_":
                in_loop = True
                headers = []
                col_map = {}
                continue

            if line == "stop_":
                in_loop = False
                headers = []
                continue

            if in_loop:
                # Reading headers or data
                if line.startswith("_nef_distance_restraint."):
                    # It's a header column definition
                    col_name = line.split(".")[1]
                    headers.append(col_name)
                    # Map simplified name to index
                    # e.g. chain_code_1 -> index 2
                    col_map[col_name] = len(headers) - 1
                else:
                    # It's a data line
                    parts = line.split()
                    if len(parts) != len(headers):
                        # Skip malformed lines or comment handling
                        continue

                    # Extract data using the map
                    try:
                        r = {
                            "chain_1": parts[col_map["chain_code_1"]],
                            "seq_1": int(parts[col_map["sequence_code_1"]]),
                            "res_1": parts[col_map["residue_name_1"]],
                            "atom_1": parts[col_map["atom_name_1"]],
                            "chain_2": parts[col_map["chain_code_2"]],
                            "seq_2": int(parts[col_map["sequence_code_2"]]),
                            "res_2": parts[col_map["residue_name_2"]],
                            "atom_2": parts[col_map["atom_name_2"]],
                            "dist": float(parts[col_map["target_value"]]),
                        }
                        restraints.append(r)
                    except (KeyError, ValueError):
                        # Log parsing error but continue
                        # logger.warning(f"Skipping malformed restraint line: {line} - Error: {e}")
                        pass

    except FileNotFoundError:
        logger.error(f"NEF file not found: {filename}")
        return []

    logger.info(f"Read {len(restraints)} restraints from {filename}")
    return restraints
