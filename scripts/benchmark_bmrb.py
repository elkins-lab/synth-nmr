"""
Benchmark synth-nmr chemical shift predictions against experimental BMRB data.

For each (PDB, BMRB) pair in the benchmark set this script:

1. Downloads the PDB coordinates and the NMR-STAR entry (cached on disk).
2. Reads the first assigned chemical shift list of the BMRB entry.
3. Aligns the BMRB sequence to the PDB chain sequence and refuses the pair if
   they do not describe the same protein (the main way a benchmark like this
   silently goes wrong: a wrong pairing still produces numbers).
4. Predicts backbone shifts with each requested method.
5. Reports N, RMSE, MAE, mean error (bias) and Pearson r per nucleus, overall
   and per protein.

A large per-protein bias for one nucleus (e.g. CA/CB off by ~2 ppm together)
usually means a referencing problem in the BMRB entry rather than a predictor
error; consider re-referencing (e.g. with LACS or PANAV) before drawing
conclusions from such an entry.

Usage:
    python scripts/benchmark_bmrb.py
    python scripts/benchmark_bmrb.py --methods empirical neural
    python scripts/benchmark_bmrb.py --pairs my_pairs.csv --markdown results.md --json results.json

The pairs CSV needs the columns pdb_id, chain, bmrb_id and name.

Choosing a new pair
-------------------
DEFAULT_PAIRS is grown deliberately, a few proteins at a time. A pair that
*looks* right is not the same as one that *is*, so each candidate is checked
against all of the following before it is added. The first three are enforced
by this script and by the tests; the rest need a human to read the BMRB entry.

1. Structure: X-ray, <= ~2.1 A, one protein entity, no nucleic acid. An NMR
   structure is not independent of the shifts being predicted, which makes it
   circular as a benchmark.
2. Pairing: sequence identity >= MIN_IDENTITY and coverage >= MIN_COVERAGE,
   which this script enforces and refuses the pair without.
3. No overlap with the training set, by PDB id, by BMRB id AND by sequence.
   An identifier check alone is not enough: 1DY5 and the training set's 7RSA
   are both ribonuclease A under different identifiers.
4. Sample: solution state, folded, in buffer alone. Excluded are solid-state
   (MAS) entries, denatured samples (urea, GdnHCl), peptide fragments, and
   entries whose ligand or metal state differs from the crystal. All of these
   exist for proteins that otherwise pass every check above.
5. Cofactors: no paramagnetic centre (haem, Fe-S cluster, Cu(II), Mn, Co, Ni,
   lanthanides). Contact and pseudocontact shifts near such a centre are far
   larger than anything these models predict. Crystallisation additives are
   not cofactors and do not disqualify a structure.
6. Referencing: a small per-nucleus bias. A mis-referenced entry shows a large
   bias with ordinary scatter, and neither identity nor coverage detects it.
   One candidate for the first expansion batch, the O. iheyensis beta-lactamase
   (3LEZ / bmr18373), passed every other check and was rejected here: its CA
   bias was +3.10 ppm and CB +4.31 ppm while N and H sat at +0.01 and +0.05,
   with scatter no worse than other entries. Such an entry would add 228
   residues of systematically wrong carbon shifts and reward a model that
   learns per-entry offsets instead of structure.

TODO (to turn this scaffold into a publishable validation):
- Keep expanding the benchmark set toward a standard test set (e.g. the
  SPARTA+ or SHIFTX2 test proteins).
- Re-reference, rather than drop, entries with a systematic CA/CB offset.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import re
import sys
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Iterator, Sequence

import biotite.structure as struc
import biotite.structure.io.pdb as pdb_io
import numpy as np

from synth_nmr.data_pipeline import MIN_COVERAGE, MIN_IDENTITY, map_residues

logger = logging.getLogger("benchmark_bmrb")

NUCLEI = ("N", "H", "CA", "CB", "C", "HA")

# Seed benchmark set: X-ray structures (1.0-2.1 A) paired with solution-state
# shifts of the folded protein. Each pair was checked for sequence identity AND
# by reading the BMRB entry: identity alone does not catch solid-state (MAS),
# denatured (urea) or peptide-fragment entries, all of which exist for these
# proteins and would distort the benchmark. Expand with the same care.
DEFAULT_PAIRS: tuple[tuple[str, str, int, str], ...] = (
    ("1UBQ", "A", 5387, "Ubiquitin"),
    ("1PGA", "A", 7280, "GB1"),
    ("1IGD", "A", 18531, "GB3"),
    ("5PTI", "A", 4968, "BPTI"),
    ("1CEX", "A", 4101, "Cutinase"),
    # Added in batch 1 of the expansion (issue #19). Every pair below is a
    # solution-state entry of the apo protein in buffer alone, with no homolog
    # in the training set and none among themselves: the highest pairwise
    # identity within this batch is 0.26, which is alignment noise between
    # unrelated folds. Resolutions are 0.83-1.14 A.
    #
    # Each was also screened for a referencing offset, by checking that the
    # per-nucleus bias against the empirical model is small. A mis-referenced
    # entry has a large bias with ordinary scatter, which identity and coverage
    # cannot detect: it would add systematically wrong shifts and reward a
    # model that learns per-entry offsets rather than structure. One otherwise
    # ideal candidate was rejected for exactly this (see the file docstring).
    ("2PPN", "A", 27738, "FKBP12"),
    ("2WUR", "A", 19069, "EGFP"),
    ("3X2L", "A", 52371, "PcCel45A"),
    ("2PNE", "A", 27473, "Snow flea AFP"),
    ("6THT", "A", 53331, "LCC PETase (ICCG S165A)"),
    ("1L3K", "A", 18728, "UP1 (hnRNP A1)"),
)

DEFAULT_CACHE = (
    Path(os.environ.get("SYNTH_NMR_CACHE", Path.home() / ".cache" / "synth-nmr")) / "bmrb-benchmark"
)

PDB_URL = "https://files.rcsb.org/download/{pdb_id}.pdb"
BMRB_URL = "https://bmrb.io/ftp/pub/bmrb/entry_directories/bmr{bmrb_id}/bmr{bmrb_id}_3.str"


# --------------------------------------------------------------------------- data


@dataclass(frozen=True)
class BenchmarkPair:
    pdb_id: str
    chain: str
    bmrb_id: int
    name: str


@dataclass
class ExperimentalShifts:
    """Shifts from one assigned chemical shift list of a BMRB entry."""

    # seq_id -> three-letter residue name
    residues: dict[int, str]
    # seq_id -> {nucleus: ppm}
    shifts: dict[int, dict[str, float]]
    shift_list_id: str


@dataclass
class PairResult:
    pair: BenchmarkPair
    identity: float
    coverage: float
    # method -> nucleus -> list of (experimental, predicted)
    values: dict[str, dict[str, list[tuple[float, float]]]] = field(default_factory=dict)


# ----------------------------------------------------------------------- download


def fetch(url: str, path: Path) -> Path:
    """Download url to path unless it is already cached."""
    if path.exists() and path.stat().st_size > 0:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading %s", url)
    tmp = path.with_suffix(path.suffix + ".part")
    with urllib.request.urlopen(url, timeout=60) as response, open(tmp, "wb") as out:
        out.write(response.read())
    tmp.replace(path)
    return path


# ---------------------------------------------------------------- NMR-STAR parsing


# A STAR value is single-quoted, double-quoted, or bare. A quote only closes the
# value when whitespace (or end of line) follows it, so apostrophes inside values
# -- common in BMRB author names and in "O5'" style atom names -- are kept.
# shlex cannot express that rule and fails on such entries.
_TOKEN_RE = re.compile(
    r"""'(?P<sq>(?:[^']|'(?=\S))*)'(?=\s|$)
      | "(?P<dq>(?:[^"]|"(?=\S))*)"(?=\s|$)
      | (?P<bare>\S+)""",
    re.VERBOSE,
)


def _tokenize(lines: Iterable[str]) -> Iterator[str]:
    """Split NMR-STAR text into tokens, honouring quotes and ';' text blocks."""
    in_block = False
    block: list[str] = []
    for raw in lines:
        if in_block:
            if raw.startswith(";"):
                yield "\n".join(block)
                block = []
                in_block = False
                remainder = raw[1:].strip()
            else:
                block.append(raw.rstrip("\n"))
                continue
        else:
            if raw.startswith(";"):
                in_block = True
                first = raw[1:].rstrip("\n")
                block = [first] if first.strip() else []
                continue
            remainder = raw.strip()
        if not remainder or remainder.startswith("#"):
            continue
        for match in _TOKEN_RE.finditer(remainder):
            yield next(g for g in match.groups() if g is not None)


def _iter_loops(lines: Iterable[str], category: str) -> Iterator[tuple[list[str], list[list[str]]]]:
    """Yield (tags, rows) for every loop whose tags belong to category."""
    tokens = _tokenize(lines)
    for token in tokens:
        if token != "loop_":
            continue
        tags: list[str] = []
        values: list[str] = []
        for token in tokens:  # noqa: B020 - walking the same token stream
            if token == "stop_":
                break
            if token.startswith("_") and not values:
                tags.append(token)
            else:
                values.append(token)
        if not tags or not tags[0].startswith(f"_{category}."):
            continue
        width = len(tags)
        rows = [values[i : i + width] for i in range(0, len(values) - width + 1, width)]
        yield [t.split(".", 1)[1] for t in tags], rows


def _common_nucleus(atom_id: str) -> str | None:
    """Map a BMRB atom name onto the nuclei the predictors report."""
    if atom_id in ("N", "H", "CA", "CB", "C"):
        return atom_id
    if atom_id in ("HA", "HA2", "HA3"):  # glycine HA2/HA3 are averaged
        return "HA"
    return None


def parse_nmrstar_shifts(path: Path, shift_list_id: str | None = None) -> ExperimentalShifts:
    """Read backbone shifts from the first (or the given) assigned shift list."""
    with open(path, encoding="utf-8", errors="replace") as handle:
        lines = handle.readlines()

    collected: dict[int, dict[str, list[float]]] = {}
    residues: dict[int, str] = {}
    chosen_list: str | None = shift_list_id

    for tags, rows in _iter_loops(lines, "Atom_chem_shift"):
        col = {t: i for i, t in enumerate(tags)}
        for row in rows:
            list_id = row[col["Assigned_chem_shift_list_ID"]]
            if chosen_list is None:
                chosen_list = list_id
            if list_id != chosen_list:
                continue
            # Only the first entity (the protein of interest in single-chain entries).
            if "Entity_ID" in col and row[col["Entity_ID"]] not in ("1", "."):
                continue
            nucleus = _common_nucleus(row[col["Atom_ID"]])
            if nucleus is None:
                continue
            try:
                seq_id = int(row[col["Seq_ID"]])
                value = float(row[col["Val"]])
            except ValueError:
                continue
            residues[seq_id] = row[col["Comp_ID"]].upper()
            collected.setdefault(seq_id, {}).setdefault(nucleus, []).append(value)

    shifts = {
        sid: {nuc: float(np.mean(vals)) for nuc, vals in atoms.items()}
        for sid, atoms in collected.items()
    }
    return ExperimentalShifts(residues=residues, shifts=shifts, shift_list_id=chosen_list or "?")


# ---------------------------------------------------------------- sequence mapping

# map_residues, MIN_IDENTITY and MIN_COVERAGE live in the package so that the
# training pipeline and this benchmark refuse mismatched pairs by the same rule.


# --------------------------------------------------------------------- predictors

ShiftDict = dict[str, dict[int, dict[str, float]]]
Predictor = Callable[[struc.AtomArray], ShiftDict]


def _empirical(structure: struc.AtomArray) -> ShiftDict:
    from synth_nmr.chemical_shifts import predict_empirical_shifts

    return predict_empirical_shifts(structure)


def _default(structure: struc.AtomArray) -> ShiftDict:
    """What users get from predict_chemical_shifts (SHIFTX2 if installed)."""
    from synth_nmr.chemical_shifts import predict_chemical_shifts

    return predict_chemical_shifts(structure)


# Checkpoint the "neural" method loads. None means the bundled default.
# Set by --neural-checkpoint, so a candidate checkpoint can be measured on the
# held-out proteins without first overwriting the one the package ships.
NEURAL_CHECKPOINT: str | None = None

# Cache the predictor: constructing one loads a checkpoint, and with an ESM-2
# embedding it also loads a language model, which is far too slow to repeat
# for every protein.
_NEURAL_PREDICTOR: object | None = None


def _neural(structure: struc.AtomArray) -> ShiftDict:
    from synth_nmr.neural_shifts import NeuralShiftPredictor

    global _NEURAL_PREDICTOR
    if _NEURAL_PREDICTOR is None:
        _NEURAL_PREDICTOR = NeuralShiftPredictor(model_path=NEURAL_CHECKPOINT)
    return _NEURAL_PREDICTOR.predict(structure)  # type: ignore[attr-defined]


PREDICTORS: dict[str, Predictor] = {
    "empirical": _empirical,
    "default": _default,
    "neural": _neural,
}


# ------------------------------------------------------------------------ metrics


def summarize(pairs: Sequence[tuple[float, float]]) -> dict[str, float]:
    """N, RMSE, MAE, mean error (predicted - experimental) and Pearson r."""
    if not pairs:
        return {
            "n": 0,
            "rmse": float("nan"),
            "mae": float("nan"),
            "bias": float("nan"),
            "r": float("nan"),
        }
    exp, pred = np.asarray(pairs, dtype=float).T
    err = pred - exp
    r = float(np.corrcoef(exp, pred)[0, 1]) if len(exp) > 2 and np.std(pred) > 0 else float("nan")
    return {
        "n": int(len(err)),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mae": float(np.mean(np.abs(err))),
        "bias": float(np.mean(err)),
        "r": r,
    }


# --------------------------------------------------------------------------- run


def load_pairs(path: Path | None) -> list[BenchmarkPair]:
    if path is None:
        return [BenchmarkPair(*row) for row in DEFAULT_PAIRS]
    with open(path, newline="") as handle:
        return [
            BenchmarkPair(r["pdb_id"].upper(), r["chain"], int(r["bmrb_id"]), r["name"])
            for r in csv.DictReader(handle)
        ]


def evaluate_pair(pair: BenchmarkPair, methods: Sequence[str], cache: Path) -> PairResult | None:
    pdb_path = fetch(PDB_URL.format(pdb_id=pair.pdb_id), cache / f"{pair.pdb_id}.pdb")
    star_path = fetch(BMRB_URL.format(bmrb_id=pair.bmrb_id), cache / f"bmr{pair.bmrb_id}_3.str")

    structure = pdb_io.PDBFile.read(str(pdb_path)).get_structure(model=1)
    structure = structure[struc.filter_amino_acids(structure) & (structure.chain_id == pair.chain)]
    if structure.array_length() == 0:
        logger.error("%s: no protein atoms in chain %s", pair.pdb_id, pair.chain)
        return None

    experimental = parse_nmrstar_shifts(star_path)
    res_ids, res_names = struc.get_residues(structure)
    mapping, identity = map_residues(
        experimental.residues, list(zip(res_ids.tolist(), res_names.tolist()))
    )
    with_shifts = [sid for sid in experimental.shifts if experimental.shifts[sid]]
    coverage = sum(1 for sid in with_shifts if sid in mapping) / max(len(with_shifts), 1)

    label = f"{pair.name} ({pair.pdb_id}:{pair.chain} / bmr{pair.bmrb_id})"
    if identity < MIN_IDENTITY or coverage < MIN_COVERAGE:
        logger.error(
            "%s refused: identity %.2f, coverage %.2f (need %.2f / %.2f)",
            label,
            identity,
            coverage,
            MIN_IDENTITY,
            MIN_COVERAGE,
        )
        return None
    logger.info(
        "%s: identity %.2f, coverage %.2f, shift list %s",
        label,
        identity,
        coverage,
        experimental.shift_list_id,
    )

    # Chain termini are excluded: the N-terminal NH3+ and C-terminal COO- are not
    # backbone amides/carbonyls and no predictor here models them.
    terminal = {int(res_ids[0]), int(res_ids[-1])}
    mapping = {b: p for b, p in mapping.items() if p not in terminal}

    result = PairResult(pair=pair, identity=identity, coverage=coverage)
    for method in methods:
        predicted = PREDICTORS[method](structure).get(pair.chain, {})
        per_nucleus: dict[str, list[tuple[float, float]]] = {n: [] for n in NUCLEI}
        for bmrb_id, pdb_id in mapping.items():
            exp_atoms = experimental.shifts.get(bmrb_id, {})
            pred_atoms = predicted.get(pdb_id, {})
            for nucleus in NUCLEI:
                if nucleus in exp_atoms and nucleus in pred_atoms:
                    per_nucleus[nucleus].append((exp_atoms[nucleus], float(pred_atoms[nucleus])))
        result.values[method] = per_nucleus
    return result


# A carbon bias this large is not a prediction error. Every accepted pair sits
# within +-1.3 ppm; the one entry rejected during the first expansion batch was
# at +3.1 (CA) and +4.3 (CB). The gap between those is wide, so the threshold
# does not need to be delicate.
REFERENCING_BIAS_PPM = 2.0
_CARBON = ("CA", "CB", "C")


def suspect_referencing(
    metrics: dict[str, dict[str, float]], threshold: float = REFERENCING_BIAS_PPM
) -> str | None:
    """Report a likely referencing offset in one entry, or None if it looks fine.

    A mis-referenced BMRB entry shifts a whole channel while leaving the
    scatter ordinary, so sequence identity and coverage both pass and the
    entry still poisons the benchmark. The signature is a large *shared* bias
    across the carbons while N and H stay near zero: a genuinely hard protein
    is scattered, not displaced.

    Args:
        metrics: per-nucleus summarize() output for one protein and method.
        threshold: smallest mean carbon error, in ppm, worth reporting.

    Returns:
        A message naming the offending nuclei, or None.
    """
    carbon = {
        n: metrics[n]["bias"]
        for n in _CARBON
        if n in metrics and metrics[n]["n"] > 0 and metrics[n]["bias"] == metrics[n]["bias"]
    }
    if not carbon or min(abs(b) for b in carbon.values()) < threshold:
        return None
    # A real offset moves the carbons the same way; opposite signs mean
    # something else is wrong and this diagnosis would be misleading.
    if len({b > 0 for b in carbon.values()}) != 1:
        return None
    detail = ", ".join(f"{n} {b:+.2f}" for n, b in carbon.items())
    return f"carbon bias {detail} ppm: check the referencing of this entry"


def build_report(results: Sequence[PairResult], methods: Sequence[str]) -> dict:
    report: dict = {"proteins": [], "overall": {}}
    for result in results:
        metrics = {m: {n: summarize(v) for n, v in result.values[m].items()} for m in methods}
        report["proteins"].append(
            {
                **asdict(result.pair),
                "identity": result.identity,
                "coverage": result.coverage,
                "metrics": metrics,
            }
        )
        # Warn once per protein, on the first method: the offset is a property
        # of the BMRB entry, so every method would report the same thing.
        if methods:
            warning = suspect_referencing(metrics[methods[0]])
            if warning:
                logger.warning(
                    "%s (%s:%s / bmr%s): %s",
                    result.pair.name,
                    result.pair.pdb_id,
                    result.pair.chain,
                    result.pair.bmrb_id,
                    warning,
                )
    for method in methods:
        report["overall"][method] = {
            n: summarize([v for r in results for v in r.values[method][n]]) for n in NUCLEI
        }
    return report


def _fmt(x: float, digits: int = 2) -> str:
    return "–" if x != x else f"{x:.{digits}f}"  # NaN check


def to_markdown(report: dict, methods: Sequence[str]) -> str:
    out = ["## Overall (all proteins pooled)", ""]
    out += ["| Method | Nucleus | N | RMSE (ppm) | MAE (ppm) | Bias (ppm) | Pearson r |"]
    out += ["|---|---|---:|---:|---:|---:|---:|"]
    for method in methods:
        for nucleus, m in report["overall"][method].items():
            out.append(
                f"| {method} | {nucleus} | {m['n']} | {_fmt(m['rmse'])} | {_fmt(m['mae'])} "
                f"| {_fmt(m['bias'])} | {_fmt(m['r'], 3)} |"
            )
    out += ["", "## Per protein (RMSE in ppm, N in parentheses)", ""]
    for method in methods:
        out += [f"### {method}", ""]
        out += ["| Protein | PDB | BMRB | Identity | " + " | ".join(NUCLEI) + " |"]
        out += ["|---|---|---:|---:|" + "---:|" * len(NUCLEI)]
        for p in report["proteins"]:
            cells = [
                f"{_fmt(p['metrics'][method][n]['rmse'])} ({p['metrics'][method][n]['n']})"
                for n in NUCLEI
            ]
            out.append(
                f"| {p['name']} | {p['pdb_id']}:{p['chain']} | {p['bmrb_id']} "
                f"| {p['identity']:.2f} | " + " | ".join(cells) + " |"
            )
        out.append("")
    return "\n".join(out)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--pairs", type=Path, help="CSV with pdb_id, chain, bmrb_id, name")
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["empirical"],
        choices=sorted(PREDICTORS),
        help="Predictors to evaluate (default: empirical)",
    )
    parser.add_argument(
        "--neural-checkpoint",
        type=str,
        help="Checkpoint for the 'neural' method (default: the bundled one)",
    )
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--markdown", type=Path, help="Write the report as Markdown")
    parser.add_argument("--json", type=Path, help="Write the full metrics as JSON")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s: %(message)s",
    )
    logger.setLevel(logging.INFO)  # always show pair accept/refuse decisions

    global NEURAL_CHECKPOINT
    NEURAL_CHECKPOINT = args.neural_checkpoint

    results = []
    for pair in load_pairs(args.pairs):
        try:
            result = evaluate_pair(pair, args.methods, args.cache_dir)
        except Exception as exc:  # keep going: one bad entry should not sink the run
            logger.error("%s / bmr%s failed: %s", pair.pdb_id, pair.bmrb_id, exc)
            result = None
        if result is not None:
            results.append(result)

    if not results:
        logger.error("No benchmark pairs could be evaluated.")
        return 1

    report = build_report(results, args.methods)
    markdown = to_markdown(report, args.methods)
    print(markdown)
    if args.markdown:
        args.markdown.write_text(markdown + "\n", encoding="utf-8")
    if args.json:
        args.json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
