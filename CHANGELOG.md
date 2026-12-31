# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed
- On Python 3.14, NumPy 2.3.2 or later is now required. Older versions do not support Python 3.14 and can silently overwrite arrays that are still in use, giving wrong results ([numpy/numpy#28681](https://github.com/numpy/numpy/issues/28681)).

### Changed
- CI no longer tests NumPy 2.2.6 on Python 3.14, a combination NumPy does not support.

## [0.14.0] - 2026-12-28

### Added
- **Type annotations in four more test files**, so the strict mypy hook can check them. Contributed by [@Iamgs05](https://github.com/Iamgs05) in [#48](https://github.com/elkins-lab/synth-nmr/pull/48).

### Fixed
- **NEF output no longer silently drops every chain but A** ([#49](https://github.com/elkins-lab/synth-nmr/issues/49)). `write_nef_chemical_shifts` took shifts keyed by chain, as its docstring says, and then wrote only `shift_data.get("A", {})` under a comment reading "Process chain A only for now as generator is single chain" -- a premise that stopped being true once synth-pdb's generator grew multi-chain sequences. A two-chain structure produced a file describing one chain, with nothing warning that the other was gone, and because the result is valid NEF that parses cleanly in pynmrstar and NEF-Pipelines, the loss was invisible unless you counted the rows. `_nef_header` compounded it: it took a flat one-letter sequence and wrote the chain code as the literal `A`, so the molecular system could not declare a second chain even when a later frame referred to one, which the restraint writer did -- its rows have always carried the real chain codes. The three public writers now accept either one chain's sequence, still meaning chain A, or a `{chain_code: sequence}` mapping. Each chain is numbered from 1 with its own `start` and `end` linking, so a reader does not run two chains together, and the shift loop writes every chain it has a sequence for. A chain whose sequence is missing is skipped with a warning naming it, rather than being named from another chain's residues. Single-chain output is byte-identical apart from the timestamp. Relaxation rates are keyed by residue number with no chain at all, so they still go to one chain, but that chain is now named in the file and a warning says which chains are unrepresented instead of assuming `A` silently.

## [0.13.0] - 2026-12-25

### Changed
- **Releasing is one action: pushing a `v*.*.*` tag.** `docs/development/release_process.md` told contributors to run `./publish.sh`, a script that is gitignored and so is not in the repository at all — a fresh clone could not follow the documented process. Worse, running it *and* pushing a tag published twice; the second upload does not fail loudly, because `gh-action-pypi-publish` is configured with `skip-existing: true`, so it silently succeeds without uploading. The document now describes the tag-triggered workflow, lists the four files that carry the version, and covers what to do when a release goes wrong. `publish.sh` stays ignored and is no longer referenced.

### Fixed
- **NEF files can be read by other software.** pynmrstar, the standard STAR parser, rejected every file, because the metadata tags were outside a saveframe. The files now follow the NEF 1.1 dictionary: the residues are in `nef_molecular_system`, every mandatory tag is present (such as `uuid`, `potential_type`, and `element` and `isotope_number` for shifts), and tags that NEF does not define are gone. Histidine is named `HIS` in restraints, as in the sequence, not `HIE` or `HID`. **If you parse these files by tag or saveframe name, check your code:** several names changed. NEF has no category for relaxation rates, so those tags now start with `_synth_nmr_relaxation` instead of `_nef_nmr_measurement`. `read_nef_restraints` reads both old and new files.
- **Two public signatures that rejected this package's own output** ([#20](https://github.com/elkins-lab/synth-nmr/issues/20)). `calculate_pcs` and `calculate_pre` typed their position arguments as `Sequence[float]`, but `spin_label_position` returns a NumPy array and is documented as feeding `calculate_pre`, so passing one to the other was a type error even though it has always worked at runtime. Both now take a `Coordinates` alias that admits either form. Likewise `fit_alignment_tensor` typed its couplings as `Mapping[int, float]` while explicitly supporting NumPy scalars, which has a test of its own; it now takes `Mapping[int, SupportsFloat]`. Both were found by annotating the tests, not by a user report, and neither changes behaviour.
- **The neural shift path matched predictions to the wrong residues when a structure held anything but amino acids** ([#41](https://github.com/elkins-lab/synth-nmr/issues/41)). `NeuralShiftPredictor.predict` and `build_dataset` in `scripts/train_neural_shifts.py` took their residue ordinals from the structure as passed in, while `build_residue_features` and `build_graph_data` both call `filter_amino_acids` first. A water, ligand, ion or rejected modified residue standing *before* a protein residue therefore shifted every later row of the neural correction against the residue it was applied to, and ran off the end of the array once the offset exceeded the number of amino acids. It went unnoticed because it depends on ordering: a typical PDB puts solvent after the protein, so the leading rows line up by luck and the overflowing tail indices land on residues with no random-coil entry, which are skipped. `1UBQ` has 134 residues against 76 amino acids and predicted correctly for exactly that reason, while `predict` on the same structure with one leading water raised `IndexError`. In training the same error was swallowed by a broad `except Exception` and logged at WARNING as a skipped structure, so a run quietly proceeded on less data than intended; that log is now an ERROR with a traceback. Both sites now filter before taking residue starts, and both check that the row count matches the residue count so a future divergence fails where the cause is visible rather than as an `IndexError` further down. The shipped checkpoint is unaffected: every structure in `TRAINING_PAIRS` parses to amino acids only, so nothing was dropped and no labels were mispaired.
- **macOS tests moved to their own workflow, so their scheduling cannot redden the Tests run.** The macOS jobs take 43 to 90 seconds, but obtaining a macOS runner is unreliable: waits from nothing to ten minutes, and when one never arrives GitHub cancels the job after about fifteen. A cancelled job fails its run, and no job-level setting prevents that — `continue-on-error` covers a failed job, not a cancelled one, which was confirmed on a run where a cancelled macOS job failed the run with that setting active. Five consecutive runs were disrupted and one check was merged past as a result, because a red or missing macOS tick had stopped carrying information. macOS now runs in `.github/workflows/tests-macos.yml`, where a stall is visible as its own mark beside a Tests result that still means something; `test.yml` covers Linux and Windows. A `concurrency` group in both supersedes a pull request's outdated runs. This changes reporting, not coverage: the macOS jobs are not required for a merge, so they are worth reading before a release or when touching anything filesystem-related. The risk is small, since there is no platform-specific code in `synth_nmr/` or `tests/`, Windows exercises the same path, case and encoding differences on reliable runners, and macOS is the maintainer's development platform. The macOS jobs run only the test suite; ruff, mypy and the coverage upload stay in `test.yml`, being platform-independent.
- **A tagged release runs the test suite before publishing.** `publish.sh` ran `pytest` and aborted on failure, but `publish.yml` never did: it built, checked the checkpoint and uploaded. A tag can be pushed at any commit, including one whose test run never finished or was never triggered, so dropping the script would have removed the only gate. The build job now runs the suite first.
- **CI exercises the `[ml]` extra it is meant to test.** The ML job installed a hand-written `torch<2.16` pin rather than the extra, so the job passed no matter what `pyproject.toml` declared and the two could drift apart unnoticed. Dependabot's proposal to relax the cap to `<2.17` ([#26](https://github.com/elkins-lab/synth-nmr/pull/26)) passed every check while installing a combination that cannot run; the breakage had to be found by hand. The job now installs `.[ml]` with the torch CPU index primary and PyPI as fallback, reapplies the matrix NumPy version afterwards, and imports `GATConv` explicitly so an incompatible torch/torch-geometric pair fails CI instead of only failing for users.
- **The source guide covers the whole package.** `scripts/build_source_guide.py` left out `neural_shifts`, `nef_io` and `validation`, and wrote its output relative to the current directory rather than the repository root. Contributed by [@Iamgs05](https://github.com/Iamgs05) in [#33](https://github.com/elkins-lab/synth-nmr/pull/33).

### Added
- **Six more proteins in the BMRB benchmark set** ([#19](https://github.com/elkins-lab/synth-nmr/issues/19)), the first batch of the expansion: FKBP12 (2PPN / bmr27738), EGFP (2WUR / bmr19069), PcCel45A (3X2L / bmr52371), the snow flea antifreeze protein (2PNE / bmr27473), the LCC PETase ICCG S165A variant (6THT / bmr53331) and UP1, the tandem-RRM region of hnRNP A1 (1L3K / bmr18728). The set goes from 5 proteins to 11, roughly tripling the shifts measured: ¹⁵N 408 → 1295, CA 424 → 1390, and carbonyl C 260 → 1151, a 4.4× gain because only two of the original five entries carried carbonyl shifts at all. Every pair is an X-ray structure at 0.83–1.14 Å paired with a solution-state entry of the apo protein in buffer alone, with no homolog in the training set and none among themselves. Pooled accuracy is CA 1.56 ppm, CB 2.68, C 1.60, N 4.47, H 0.77, HA 0.39; the hero figure and its alt text are regenerated from the new set.
  **The selection procedure is now written out** in the `scripts/benchmark_bmrb.py` docstring, because three of its six checks are ones an identifier comparison cannot make: homology to a training protein under a different identifier (1DY5 and the training set's 7RSA are both ribonuclease A), paramagnetic cofactors, and referencing offsets.
- **A referencing screen for benchmark entries**, `suspect_referencing` in `scripts/benchmark_bmrb.py`, which warns during an ordinary run when a protein's carbon channel is displaced. A mis-referenced BMRB entry shifts a whole channel while leaving the scatter ordinary, so sequence identity and coverage both pass and the entry still poisons the benchmark. It caught a real case: the *O. iheyensis* β-lactamase (3LEZ / bmr18373) passed every other check — 1.25 Å, apo, solution state, 260 residues, identity and coverage both 1.00 — but its CA bias was +3.10 ppm and CB +4.31 while ¹⁵N and ¹H sat at +0.01 and +0.05. It was rejected rather than added, and is kept as a regression test.
- **Optional ESM-2 language model embeddings for the neural shift model** ([#16](https://github.com/elkins-lab/synth-nmr/issues/16)), **off by default because they were measured not to help.** The new `synth_nmr/embeddings.py` appends a per-residue ESM-2 vector to the 74 hand-designed features: `embed_structure(structure, model_name)`, four checkpoints from 8M (320 dims) to 650M (1280 dims), a disk cache keyed by sequence and checkpoint, and sequence windowing for chains past the model's 1022-residue context. `build_residue_features` and `build_graph_data` take an `embedding=` argument, `scripts/train_neural_shifts.py` takes `--embedding-model`, and `scripts/benchmark_bmrb.py` takes `--neural-checkpoint` so a candidate can be measured without overwriting the shipped one. Checkpoints now record `embedding_model` and their true input width, so one trained with embeddings cannot be loaded as one trained without; a checkpoint whose width contradicts its embedding is refused, and asking for an embedding a checkpoint lacks warns rather than silently ignoring it. The optional extra is `synth-nmr[embeddings]`, which installs `transformers` rather than `fair-esm` (unreleased since 2022 and pinned to old torch APIs).
  **Measured on the five held-out benchmark proteins, over four seeds**, a 480-dim ESM-2 35M embedding makes the model worse on five of six nuclei: N 4.23 → 4.90 ppm, CA 1.54 → 1.76, C 1.44 → 1.52, HA 0.412 → 0.427, H unchanged, with CB the one gain at 2.53 → 2.27. The seed ranges do not overlap, so these are real. Most of the N penalty is a *systematic per-protein offset* rather than scatter (4.19 → 5.01 RMSE, but 4.10 → 4.49 after removing each protein's own bias), and the homologous GB1 and GB3 are both pushed about +4 ppm — the signature of a model keying on sequence identity to memorise per-entry referencing, which eight training proteins actively reward. Stronger weight decay and a smaller 8M embedding did not change the conclusion. A residue-level split hides the effect entirely (2.07 vs 2.09 ppm overall), which is why it is not the measure. The constraint is the dataset's eight proteins, not the architecture, so this waits on [#19](https://github.com/elkins-lab/synth-nmr/issues/19). All of this is written up in `docs/science/embeddings.md`.
- **Paramagnetic relaxation enhancements (PRE)**, completing [#15](https://github.com/elkins-lab/synth-nmr/issues/15). `calculate_pre(structure, label_position, tau_c_ns, field_mhz, rate, atom_names, spin, g_factor)` in `synth_nmr/paramagnetic.py` gives Γ₂ (default) or Γ₁ in s⁻¹ from the dipolar Solomon–Bloembergen equations, electron-frequency terms included. The output uses the same nested layout as `calculate_pcs`. The field is the proton frequency in MHz, as in `calculate_relaxation_rates`, and each nucleus's gyromagnetic ratio comes from its element (H, N or C). `spin` and `g_factor` default to a nitroxide (S = ½, g = 2.0023) and cover Gd³⁺ (S = 7/2) and Mn²⁺ (S = 5/2). `spin_label_position(structure, res_id, chain_id, atom_name="CB")` gives a label position from a residue number. It is documented as a stand-in, since a nitroxide's electron sits about 6 Å beyond C-beta and moves. The tests check the dipolar constant against Battiste & Wagner's published K = 1.23 × 10⁻³² cm⁶ s⁻², a Γ₂ worked out by hand from it, and an independent Solomon–Bloembergen calculation for both rates. They also cover the 1/r⁶ law, Γ₁ = Γ₂ in the extreme-narrowing limit, the τc and field dependence, the ¹⁵N gyromagnetic ratio, and S(S+1) scaling. The equations, symbols and limitations are in `docs/science/paramagnetic.md`.
- **Pseudocontact shifts (PCS)**, the first paramagnetic observable ([#15](https://github.com/elkins-lab/synth-nmr/issues/15)). `calculate_pcs(structure, metal_position, delta_chi_ax, delta_chi_rh, euler_angles)` in the new `synth_nmr/paramagnetic.py` predicts the shift that an anisotropic paramagnetic centre, such as a bound lanthanide, induces at each nucleus. It uses the point-dipole equation (Bertini, Luchinat & Parigi, 2002) and returns ppm in the `{chain_id: {res_id: {atom_name: ppm}}}` layout of `predict_chemical_shifts`, so a PCS can be added to a predicted shift. Units are explicit: coordinates in Å, Δχ in 10⁻³² m³ as in the literature, and shifts in ppm. The sign convention is δ(para) − δ(dia), so a positive Δχ_ax moves nuclei along the principal axis to higher ppm and nuclei in the equatorial plane to lower ppm. The tensor orientation uses the same ZYZ Euler convention as `AlignmentTensorFit`. The tests check the distance and angular dependence, including the magic angle and the rhombic term, against values worked out by hand, separately from the code's tensor form. They also cover the sign convention explicitly. The equations, symbols and the limits of the point-dipole model are in `docs/science/paramagnetic.md`. PREs, the other half of #15, will follow separately.
- **Fitting the RDC alignment tensor from measured couplings** ([#14](https://github.com/elkins-lab/synth-nmr/issues/14)). `fit_alignment_tensor(structure, experimental_rdcs)` is the inverse of `calculate_rdcs`: it solves for the five independent tensor elements by SVD least squares (Losonczi et al., 1999), so it needs no starting guess and returns the global optimum. It then diagonalises the tensor to report `Da`, `R`, the principal axes as a rotation matrix and ZYZ Euler angles, the Q-factor, Pearson *r*, RMSD and the back-calculated couplings. It uses the same residue selection and tensor convention as `calculate_rdcs`, and the tests verify the round trip: couplings generated for a known `Da` and `R` fit back to them, in the principal axis frame and in an arbitrarily rotated one. It refuses fewer than five matched couplings, and bond vectors that cannot constrain all five elements (all parallel or coplanar), rather than return a number. It reports the design matrix's condition number, since clustered vectors give a poorly determined tensor even when the Q-factor looks good. Documented, with the equations, in `docs/science/rdcs.md`.
- **A `Release dry run` workflow**, run by hand from the Actions tab, does everything a tagged release does except publish: it checks that `pyproject.toml`, `synth_nmr/__init__.py`, `CITATION.cff` and `CHANGELOG.md` all agree on the version, runs the suite, builds both distributions, confirms the trained checkpoint is in each, runs `twine check`, prints what would be uploaded, and keeps the distributions as an artifact so they can be installed into a clean environment. It replaces `./publish.sh test`, which uploaded to TestPyPI and was deleted with the rest of the manual release path; a dry run answers "would this release be correct?" without spending a version number. It is a separate workflow from `publish.yml`, with no credentials and no publish step, so a manual trigger cannot upload by mistake. Its version check also closes a real gap: tests compare `CITATION.cff` with `pyproject.toml`, but nothing compared `synth_nmr.__version__` with either — `tests/test_integration.py` only asserts it looks like a version, so a package reporting the wrong version would have passed every check.
- **Type annotations in seven more test files**, so the strict mypy hook can check them. Contributed by [@llnzfr](https://github.com/llnzfr) in [#44](https://github.com/elkins-lab/synth-nmr/pull/44).

### Removed
- The unused `load_pdb_directory()` and the `--experimental-data` option, which did nothing, from the training script. Contributed by [@Iamgs05](https://github.com/Iamgs05) in [#32](https://github.com/elkins-lab/synth-nmr/pull/32).

## [0.12.0] - 2026-12-21

### Changed
- **The bundled neural checkpoint is retrained** on the corrected `TRAINING_PAIRS`. The checkpoint that shipped before had learned from the mismatched labels, and on the independent five-protein benchmark it was far worse than the empirical model on every nucleus (CB 11.86 vs 2.76 ppm RMSE, CA 4.23 vs 1.57, N 6.12 vs 4.32, and H anti-correlated at *r* = −0.105). Retrained, it is at least as good as the empirical model on most nuclei: N 4.19 vs 4.32 ppm, CB 2.42 vs 2.76, C 1.41 vs 1.67, CA 1.55 vs 1.57, with H (0.77 vs 0.75) and HA (0.41 vs 0.38) marginally worse. A sweep over four seeds confirms the gains are not a lucky initialisation.
- **Training is reproducible**: `train()` now seeds torch, so weight initialisation and per-epoch shuffling follow `--random-state`. Two runs at the same seed produce bit-identical weights. Saving a checkpoint also works again — the retraining path had been broken since `model_type` was added to `NeuralShiftPredictor`, and raised `AttributeError` before it could write a file.
- **Tool versions are pinned**, so that a release of a tool can no longer turn CI red without a change to the code. `ruff` and `mypy` are pinned exactly in the `[dev]` extra (`ruff==0.17.8`, `mypy==2.5.0`) because both gate CI on rules that change between releases; `pytest`, `pytest-mock` and `pytest-cov` keep their floors and gain upper bounds. The documentation toolchain moves to a pinned `requirements-docs.txt`, which `.github/workflows/docs.yml` installs. `requirements-dev.txt` now matches the `[dev]` extra and includes the `mypy` it was missing.
- **Pre-commit hooks agree with CI**: the `ruff` revision tracks the pinned `ruff`, with `ruff-format` restricted to Python files (v0.17 added Markdown to that hook, which would reformat code blocks in `README.md` and `docs/` that CI does not touch). The `mypy` hook moves to v2.5.0, matching the pinned `mypy`, and is scoped to `synth_nmr/`, matching CI's `mypy synth_nmr`. At v1.15.0 that hook could no longer run at all against current numpy, whose stubs use `type` statements it cannot parse; it had been passing only from stale pre-commit caches. It no longer checks `tests/`, where mypy 2.5.0 reports 281 pre-existing errors across 27 files.
- **README**: Restructured to lead with what the package does and why, with a comparison table of the observables, a Validation section, and the CLI and API details moved to links into the documentation.
- **`TRAINING_PAIRS` format (breaking)**: entries are now `(PDB_ID, chain, BMRB_ID, name)` rather than `(PDB_ID, BMRB_ID)`. `load_matched_dataset` accepts a `pairs` argument for custom sets.
- **Python support (breaking)**: Now requires Python 3.11 or newer (`requires-python = ">=3.11"`); classifiers updated to 3.11–3.14 to match the CI matrix. Python 3.8–3.10 are no longer supported.
- **Repository**: All GitHub, documentation, Colab and Zenodo links now point to the `elkins-lab` organization.
- **Citation**: README badge and BibTeX now use the Zenodo concept DOI `10.5281/zenodo.18855128`, which always resolves to the latest release.

### Fixed
- **`synth-nmr[ml]` installed a combination that cannot run**: `torch` is now capped below 2.16 in that extra. torch 2.16 removed `torch.jit.script`, which torch-geometric 2.8.1 calls while importing `torch_geometric.llm`, so importing the GNN path raised `AttributeError`. torch-geometric declares no torch constraint of its own, so pip paired the two and any fresh `pip install "synth-nmr[ml]"` was broken. Found by installing the extra in CI for the first time.
- **The trained checkpoint was missing from the published package (important)**: `synth_nmr/models/neural_shifts_v1.pt` is data rather than code, and nothing declared it as package data, so it was absent from every wheel and sdist on PyPI — verified against the published 0.11.6 artifacts. Anyone who installed from PyPI or conda and constructed a `NeuralShiftPredictor()` silently got **random weights**, announced only at `logging.INFO`, which is hidden by default. The checkpoint now ships via `[tool.setuptools.package-data]` and `MANIFEST.in`, the fallback logs at `WARNING` and says the predictions are meaningless, and the publish workflow fails the release if either distribution lacks it. The default `predict_chemical_shifts` path was unaffected, as it uses SHIFTX2 or the empirical model.
- **`requirements.txt` contradicted the package**: it capped NumPy at `<2.0` while `pyproject.toml` allowed NumPy 2 and CI tested 2.2.6 and 2.3.5, so anyone installing from that file got a constraint the package does not have. It was also missing `synth-core`, a runtime dependency. Nothing in the repository referenced the file, which is why the drift went unnoticed.
- **Training data (important)**: 9 of the 11 entries in `TRAINING_PAIRS` paired a structure with the BMRB entry of a *different protein* — `1GB1` (protein G) was matched to DsbA shifts, `1C08` (an antibody) to ubiquitin unfolded in urea, and the comments naming each protein were mostly wrong too. Any model trained on that list, and `scripts/benchmark_experimental.py`, learned from or reported on mismatched labels. The list is now eight verified pairs (barnase, RNase A, RNase H, HPr, CspA, staphylococcal nuclease, CheY, alpha-1-antitrypsin), each checked for sequence identity *and* read to exclude solid-state, denatured, peptide-fragment and ligand-complex entries, which sequence identity alone does not catch.
- **Residue numbering (important)**: `load_matched_dataset` assumed a BMRB sequence ID equals the PDB residue ID. The two disagree often — for CheY they disagree for every residue — so shifts were attached to the wrong residues with no error. Shifts are now aligned onto the structure with `map_residues` and returned keyed by the structure's own residue IDs; pairs below 95% identity or 80% coverage are refused rather than returned with mismatched labels.
- **Chain selection**: `load_matched_dataset` returned every protein chain of a structure while scoring shifts against one entity, so labels could land on the wrong copy. The chain is now named in `TRAINING_PAIRS` and selected on load.
- **Tests downloaded into the repository and needed the network**: three separate leaks, all of which wrote into `data/` on every run. `test_train_gnn_script_execution` re-executed `train_gnn` with `runpy` after deleting it from `sys.modules`, so the fresh import rebound the real loader and the mock stopped applying; the deletion also left later tests holding a different module object than the one `mock.patch` patched, so they too fetched every training structure (they now use `mocker.patch.object` on the module they call into, and the `sys.modules` entry is restored). `test_cli_validate_shifts` patched this process while the CLI ran in a subprocess, so the patches never applied: it downloaded BMRB 17769 and then asserted nothing at all (its body was `pass`). It now runs the subprocess in a temporary directory with the entry already cached, and asserts the validation output.
- **Documentation**: Corrected the `calculate_relaxation_rates` example and API reference (`field_mhz`, `tau_m_ns`, `s2_map`); noted that NOE, relaxation and RDC calculations need hydrogens; CLI examples use the installed `synth-nmr-cli` command; quoted `pip install "synth-nmr[...]"` so extras work in zsh.
- **Docs build**: `mkdocs.yml` now uses `pymdownx.arithmatex.arithmatex_fenced_format` for `math` fences; `fence_mathjax_format` was removed in pymdown-extensions 14.0 and broke the GitHub Pages deploy.
- **Testing**: Tests no longer write into the repository or need network access; a stray call downloaded 20 PDB/BMRB files into `./nonexistent` on every run. Removed those accidentally committed files and `test_traj.pdb`.

### Added
- **Source guide generator**: `scripts/build_source_guide.py` bundles the README, the roadmap, the `docs/science/` pages and the public docstrings of the core modules into one Markdown file for upload to a tool such as NotebookLM. It parses the modules with `ast` rather than importing them, so it runs without the package's dependencies installed, and writes to the gitignored `build/` directory because a committed copy would go stale on the next change. Contributed by [@Iamgs05](https://github.com/Iamgs05) in [#25](https://github.com/elkins-lab/synth-nmr/pull/25).
- **README figure**: predicted against experimental backbone shifts for the five held-out benchmark proteins, one panel per nucleus, in light and dark variants selected by `<picture>`. Generated by `scripts/make_hero_figure.py`, which imports `scripts/benchmark_bmrb.py` rather than reimplementing it, so the figure and the Validation section cannot disagree about what was measured. A test checks that every image the README references is actually committed.
- **CI covers the neural code**: one Linux job now installs the optional `[ml]` stack with CPU-only torch. Until now CI installed `[dev]` only, so torch was never present, every neural test skipped, and `synth_nmr/neural_shifts.py` ran at 41% line coverage — a change to that module could not be checked by CI at all. With the extra job it reaches 100%.
- **Dependency updates**: `.github/dependabot.yml` gives the pins an update path, weekly, for both `pip` and `github-actions`. Action bumps and each toolchain (lint and types, testing, docs) are grouped into one pull request apiece; runtime dependencies stay ungrouped, because a NumPy or biotite bump can change numerical results and deserves its own test run. The `pip` updates use `versioning-strategy: increase-if-necessary`, so an open-ended floor that already allows the new release is left alone and only constraints that genuinely exclude it are changed. Dependabot does not support pre-commit, so the revs in `.pre-commit-config.yaml` still have to be moved by hand alongside a `ruff` or `mypy` bump.
- **Requirements consistency**: tests keep `requirements.txt` and `requirements-dev.txt` in step with `pyproject.toml`, which is what pip actually installs from.
- **Validation**: `scripts/benchmark_bmrb.py` compares predicted backbone chemical shifts against experimental BMRB data for five high-resolution X-ray structures (ubiquitin, GB1, GB3, BPTI, cutinase), reporting RMSE, MAE, bias and Pearson *r* per nucleus, pooled and per protein, as Markdown or JSON. Its proteins are deliberately disjoint from `TRAINING_PAIRS`, and a test enforces that.
- **Citation**: `CITATION.cff` enables GitHub's "Cite this repository" button; a test keeps its version in step with `pyproject.toml`.
- **Parsing**: `parse_bmrb_residue_names` and `map_residues` in `synth_nmr.data_pipeline` align a BMRB entry to a structure by sequence.
- **Testing**: `tests/test_readme_examples.py` runs the README quick start, and `tests/test_cli.py` exercises the installed `synth-nmr-cli` entry point.
- **Typing**: Fully type-hinted `tests/test_cli.py`, `tests/test_trajectory.py` and `tests/test_readme_examples.py` so the strict pre-commit mypy hook passes.
- **Tooling**: The pre-commit `check-yaml` hook runs with `--unsafe` so it accepts the `!!python/name` tags in `mkdocs.yml`.
- **CI**: GitHub Actions moved to their Node 24 releases (checkout v7, setup-python v7, cache v6, upload-artifact v7, download-artifact v8, codecov-action v7, action-gh-release v3); the `FORCE_JAVASCRIPT_ACTIONS_TO_NODE24` workaround is removed.
- **CI**: macOS jobs reduced to Python 3.11 and 3.14, since capacity-constrained macOS runners were leaving jobs unscheduled.

### Removed
- `generate_synthetic_structures()` from `scripts/train_neural_shifts.py`, which nothing called and which depended on `synth-pdb` being installed. Contributed by [@Iamgs05](https://github.com/Iamgs05) in [#24](https://github.com/elkins-lab/synth-nmr/pull/24).
- 18 cached PDB and BMRB files in `data/` (5.1 MB) left over from the old `TRAINING_PAIRS` list and referenced by nothing: `1A1X`, `1BRV`, `1C08`, `1P7E`, `1R0B`, `2A3D`, `2HBB`, `2LZM`, and `bmr15844`, `bmr17769`, `bmr4057`, `bmr4375`, `bmr5387`, `bmr6457`, `bmr6497`, `bmr68`, `bmr7111`, `bmr7359`. `data/bmr17769.str` duplicated the copy in `tests/data/`, which is the one the tests read. The files still used by `scripts/benchmark_j_couplings.py` and `tests/test_bmrb_validation.py` (`1D3Z.pdb`, `1GB1.pdb`, `1UBQ.pdb`, `bmr6488.str`) are kept; everything else `data/` holds is a download cache that rebuilds on demand.
- `synth_nmr_source_guide.txt`, a hand-maintained NotebookLM bundle that had gone stale. It is now generated on demand by `scripts/build_source_guide.py` instead.
- `black` from `requirements-dev.txt`; contributor docs now use `ruff format`, matching CI and pre-commit.

## [0.11.6] - 2026-06-30

### Fixed
- **Test Coverage**: Achieved 100% test coverage across all `synth_nmr` modules by adding `tests/test_final_coverage.py` and resolving missing edge case branches.
- **Testing**: Added `tests/conftest.py` with `atom_array_factory` shared fixture to generate dummy geometries and mitigate Biotite SASA division-by-zero warnings. Fully type-hinted the `test_relaxation.py` module for strict mypy compliance.
- **Typing**: Resolved overly strict stack assignments in `AtomArrayStack` that crashed `mypy`.
- **Documentation**: Added comprehensive module and function-level docstrings, resolving all missing docstring errors. Added 6 new API markdown documentation pages to MkDocs (`data_pipeline.md`, `nef_io.md`, `neural_shifts.md`, `structure_utils.md`, `trajectory.md`, `validation.md`).

## [0.11.3] - 2026-06-07

### Security
- Removed compromised `polyfill.io` CDN script from MkDocs configuration to resolve supply-chain vulnerability.

## [0.11.2] - 2026-05-27

### Fixed
- **Core Modules**: Resolved scientific inaccuracies and defects across core calculation modules.
- **Typing**: Resolved `mypy` type errors (no-any-return) across multiple modules.
- **Metadata**: Corrected license specification in `pyproject.toml` to PEP 621 compliant table form.

### Changed
- **Dependencies**: Lifted version caps to support NumPy 2.x and modern JAX stack.
- **Documentation**: Overhauled `README.md` for improved clarity and aesthetics.

## [0.11.0] - 2026-05-18

### Added
- **Argparse CLI**: Replaced manual argument parsing with a robust `argparse` implementation. Added support for subcommands and improved error handling while maintaining interactive mode.
- **Carbon Ring Currents**: Expanded empirical chemical shift predictions (SPARTA+ fallback) to include ring current effects for Carbon-alpha (CA) and Carbon-beta (CB) atoms.

### Changed
- **Vectorized Trajectory Analysis**: Refactored `TrajectoryEnsemble` to use `biotite.structure.AtomArrayStack`. This drastically reduces memory usage and enables high-speed vectorized ensemble averaging using NumPy.
- **S² Performance**: Fully vectorized the `compute_s2_from_trajectory` function, resulting in a ~100x speedup for large MD trajectories.

### Fixed
- **CLI Robustness**: Improved handling of invalid input values in the CLI with clear error messages.
- **Test Coverage**: Added targeted tests for CLI validation, export commands, and trajectory edge cases, reaching 95% total coverage.

## [0.10.0] - 2026-03-30

### Fixed

- **Relaxation Calculations**: Corrected scaling factors in $R_1$, $R_2$, and NOE calculations. Fixed a frequency term sign error for Heteronuclear NOEs in `relaxation.py`.

### Added

- **Scientific Benchmark Suite**: New automated validation for Chemical Shift Index (CSI), J-couplings, RDC distributions, and relaxation parameters in `tests/test_scientific_benchmarks.py`.
- **Dependency Management**: Added `requests` to `requirements-dev.txt` for automated benchmark data retrieval.

### Changed

- **Code Quality**: Resolved all Ruff and mypy errors to improve codebase maintainability and type safety.

## [0.9.0] - 2026-03-29

### Added

- **Security Policy**: Added `SECURITY.md` for security policy and vulnerability reporting.
- **Issue Templates**: Updated issue templates for better bug tracking and feature requests.

### Changed

- **Modernized NMR Infrastructure**: Vectorized core modules (J-coupling and relaxation rate calculations) using NumPy, replacing iterative approaches with highly performant arrays.
- **CLI Refactoring**: Refactored CLI interactive handlers to improve modularity and testability.
- **Test Suite Expansion**: Expanded test suite to 320 tests, achieving project-wide coverage.
- **Ensemble Processing Optimization**: Optimized trajectory and ensemble processing for handling large MD datasets efficiently.
- **Code Quality**:
  - Integrated Ruff for high-performance linting and formatting, replacing Black/Flake8.
  - Resolved `mypy` static analysis errors and enforced comprehensive `PEP 484` type hint compliance.

### Fixed

- **NOE Processing**: Fixed synthetic NOE processing bug in ensemble averaging logic.
- **Backbone Angles**: Resolved test error caused by a mismatch in backbone angles count (76) versus residue count (134).

## [0.8.0] - 2026-03-10

### Changed

- **Breaking Change**: Renamed the `coupling` module to `j_coupling` to better
  reflect its purpose and avoid ambiguity.  Integration points using
  `synth_nmr.coupling` must now use `synth_nmr.j_coupling`.
- **`synth_nmr/j_coupling.py`**: Refactored the module with significantly expanded
  J-coupling capabilities.
    - Added `calculate_ha_hb_coupling()` — side-chain chi1-dependent 3J(Ha, Hb)
      prediction using Karplus constants.
    - Added `calculate_c_cg_coupling()` — chi1-dependent 3J(C', Cg) prediction
      providing an unambiguous probe for side-chain rotamers.
    - Added extensive educational documentation on the physics of J-coupling, the
      Karplus curve, and the importance of side-chain rotamer distributions.
    - Standardized internal dihedral calculation logic to ensure consistency across
      backbone and side-chain measurements.

## [0.7.2] - 2026-03-04

### Fixed

- **`synth_nmr/relaxation.py`** — `calculate_relaxation_rates()`: Heteronuclear NOE
  values were identical for every residue (a flat horizontal line), regardless of
  backbone flexibility.  Root cause: when the fast internal motion timescale `tau_f`
  defaults to 0, the order parameter S² cancels exactly in the ratio of the
  cross-relaxation rate to R₁, making NOE a function of τ_m and field strength only.
  Fix: a per-residue `tau_f` is now derived from S² using the heuristic
  `tau_f = (1 − S²) × 500 ps + 50 ps` (range 50–550 ps), consistent with
  MD-derived backbone timescales.  Flexible residues (low S²) now correctly produce
  lower HetNOE values (approaching 0 and negative) while rigid secondary-structure
  elements (high S²) give HetNOE ≈ 0.5–0.8, matching experimental profiles.
  Reference: Lipari & Szabo (1982) *J Am Chem Soc* **104**:4546.

## [0.7.0] - 2026-03-03


### Added

- **MD Trajectory / Ensemble NMR** (`synth_nmr/trajectory.py`): New module for
  multi-frame NMR analysis.  Features:
    - `load_trajectory()` — load NMR ensembles or MD trajectories from a list of
      `AtomArray` frames (or MDTraj `Trajectory` objects).
    - `compute_s2_from_trajectory()` — backbone S² order parameters via
      Lipari-Szabo vector autocorrelation ($S^2 = |\langle\hat{\mu}\rangle|^2$).
    - `ensemble_average_shifts()` — arithmetic mean across conformers (fast exchange).
    - `ensemble_average_noes()` — $r^{-6}$-weighted effective distances
      ($r_\text{eff} = \langle r^{-6}\rangle^{-1/6}$).
    - `ensemble_average_rdcs()` — arithmetic mean RDC over ensemble.
    - Full test suite in `tests/test_trajectory.py` (45 tests, all passing).
- **SHIFTX2 integration** (`synth_nmr/chemical_shifts.py`): `predict_chemical_shifts()`
  now uses SHIFTX2 (Han et al. 2011) when available in PATH, achieving ~0.44 ppm Cα
  RMSD vs ~0.9–1.1 ppm for the built-in SPARTA+ model.  Automatic fallback to SPARTA+
  with a logged warning if SHIFTX2 is absent or crashes.  New `ShiftX2Predictor` class
  available for direct use.
- **New tutorial**: `docs/tutorials/ensemble_nmr_analysis.ipynb` — 8-cell Google Colab
  notebook demonstrating S², ensemble-averaged shifts, NOE r⁻⁶ vs arithmetic mean, and
  RDC ensemble averaging using the 1D3Z 10-conformer Ubiquitin NMR ensemble.
- **New science doc**: `docs/science/shiftx2.md` — comprehensive guide to SHIFTX2
  integration (accuracy comparison table, installation instructions, API reference,
  fallback logic diagram, and automated test coverage table).

### Changed

- **`synth_nmr_cli.py`**: CLI `ensemble` commands now correctly merge the nested
  `{method: {res_id: {atom: shift}}}` dict from `predict_chemical_shifts()` before
  passing to `ensemble_average_shifts()`.  Added `Dict` and `Tuple` to typing imports.
  Added `# type: ignore[attr-defined]` for `noe_dict.items()` where mypy cannot
  resolve the type.
- **`docs/tutorials/advanced_observables.ipynb`**: Upgraded with improved
  visualisations (J-coupling coloured by secondary structure, NOE dual-panel figure
  showing pair count vs. r⁻⁶ signal power, RDC bar chart with sign colouring) and a
  new Section 5 — ensemble NOE effects with r_eff vs r_arith scatter and per-residue
  error bar chart.
- **`docs/tutorials/relaxation_analysis.ipynb`**: Upgraded to a 4-panel relaxation
  figure (R₁, R₂, hetNOE, S²) and a new Section 5 comparing heuristic S² against
  trajectory-derived S² from the 10-conformer ensemble, with Pearson correlation plot.
- **`mkdocs.yml`**: Added Ensemble NMR Analysis tutorial and SHIFTX2 Integration
  doc page to site navigation.
- **`README.md`**: Added PyPI version, Python versions, Ruff, Mypy, and License
  badges; added fourth Colab badge for Ensemble NMR Analysis tutorial; added
  `pip install synth-nmr[trajectory]` install variant; added MD Trajectory /
  Ensemble NMR to Features list.

### Fixed

- **`synth_nmr/synth_nmr_cli.py`** (ruff E713): `not args[j].lower() in (...)` →
  `args[j].lower() not in (...)`.
- **`tests/test_trajectory.py`** (ruff F841): Removed unused `frames` list
  comprehension in `test_returns_dict_of_residue_ids`.
- **`synth_nmr/trajectory.py`** (mypy no-redef): Renamed local variable `frames` to
  `mdtraj_frames` in MDTraj object loading branch.
- **Tutorial notebooks**: Fixed `AttributeError` in ensemble NOE cells —
  `calculate_synthetic_noes()` returns a `list` of dicts, not a nested dict; replaced
  incorrect `raw.items()` iteration with a `for entry in raw:` loop.



## [0.6.1] - 2026-02-21

### Changed
- **Numpy Compatibility**: Relaxed numpy dependency pin to `<3.0` to resolve binary incompatibilities (`numpy.dtype size changed`) encountered when installed alongside `numpy 2.x`.
