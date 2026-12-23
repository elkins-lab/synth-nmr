# Language Model Embeddings (ESM-2)

The neural shift predictor describes each residue with 74 hand-designed numbers: which amino acid it is, its backbone dihedrals, how buried it is, its secondary structure, and the identity of its two sequence neighbours. Every one of those was chosen by someone who knew what moves a chemical shift.

A **protein language model** offers a different kind of feature. ESM-2 (Lin *et al.*, *Science* 2023) was trained on roughly 65 million sequences with a masked-token objective: hide one residue and predict it from the rest of the chain. Doing that well requires learning which positions are conserved, which co-vary — a signal of spatial contact — and what structural context a local motif implies. The representation it builds for each residue is a dense vector carrying that sequence context.

For chemical shifts the appeal is specific. The 74 features see only the two adjacent residues in sequence, so anything longer-range *in sequence* is invisible to them, even though the structure-derived features do capture spatial neighbours. An embedding carries the whole chain's context into every residue's vector.

## Using Them

Embeddings are **optional** and off by default. ESM-2 is a large download and the package stays fully usable without it.

```bash
pip install "synth-nmr[embeddings]"   # adds transformers; torch comes from [ml]
```

```python
from synth_nmr.embeddings import embed_structure
from synth_nmr.neural_shifts import build_residue_features

embedding = embed_structure(structure, "esm2_t12_35M_UR50D")  # [n_residues, 480]
features = build_residue_features(structure, embedding=embedding)  # [n_residues, 554]
```

To train with them, and to benchmark the result against the shipped model:

```bash
python scripts/train_neural_shifts.py --embedding-model esm2_t12_35M_UR50D --output cand.pt
python scripts/benchmark_bmrb.py --methods neural --neural-checkpoint cand.pt
```

Four checkpoints are supported, from `esm2_t6_8M_UR50D` (320 dims, ~30 MB) to `esm2_t33_650M_UR50D` (1280 dims, ~2.5 GB). Embeddings depend only on the sequence and the checkpoint, so they are cached on disk; recomputing them every epoch would otherwise dominate training, since a forward pass costs far more than the gradient step that consumes it.

A checkpoint records which embedding it was trained with, because the embedding widens the input layer. Loading a checkpoint restores its own setting, since weights and features have to agree, and a checkpoint whose recorded width contradicts its recorded embedding is refused rather than used.

## Do They Help? Measured: No

**They do not improve this model, and on most nuclei they make it clearly worse.** The embedding is implemented, tested and documented, but the shipped checkpoint does not use it.

The honest test is held-out *proteins*, not held-out residues. The benchmark proteins of `scripts/benchmark_bmrb.py` share none of the eight in `TRAINING_PAIRS`, and a test enforces that. The measurement below was made against the five proteins the benchmark held at the time; it has since grown ([#19](https://github.com/elkins-lab/synth-nmr/issues/19)), so the absolute figures are not comparable with a benchmark run today, though the comparison between the two arms stands, both having been measured on the same five. Below, each column is the mean over four training seeds (42–45), ± the spread across them, so a difference can be told from initialisation luck. The control is identical in every respect but the embedding.

| Nucleus | 74 features | + ESM-2 35M (480 dims) | Change |
|---|---|---|---|
| N  | 4.23 ± 0.05 | 4.90 ± 0.09 | **+0.67 worse** |
| H  | 0.78 ± 0.01 | 0.77 ± 0.01 | unchanged |
| CA | 1.54 ± 0.01 | 1.76 ± 0.07 | **+0.22 worse** |
| CB | 2.53 ± 0.07 | 2.27 ± 0.08 | **−0.26 better** |
| C  | 1.44 ± 0.02 | 1.52 ± 0.03 | +0.08 worse |
| HA | 0.412 ± 0.003 | 0.427 ± 0.005 | +0.015 worse |

RMSE in ppm; lower is better. For N, CA, CB, C and HA the seed ranges do not overlap, so these are real effects rather than noise.

Note what a residue-level split would have told you instead: on held-out *residues* of the training proteins, the two models score 2.07 and 2.09 ppm overall — indistinguishable, and flattering. The whole effect appears only when the test proteins are genuinely unseen.

### Why It Fails: Per-Protein Offsets

The degradation is not mostly extra scatter. It is a systematic offset that differs from protein to protein. Removing each protein's own mean error leaves:

| Nucleus | Control RMSE → scatter only | ESM-2 RMSE → scatter only |
|---|---|---|
| N | 4.19 → 4.10 | 5.01 → 4.49 |
| CA | 1.55 → 1.43 | 1.83 → 1.64 |

Most of the N penalty is bias, not noise. Per protein, the control's N bias spans −0.2 to +1.6 ppm (sd 0.8); with the embedding it spans −0.5 to +4.1 ppm (sd 2.1). The two worst cases are telling: GB1 and GB3, two closely homologous protein G domains, are *both* pushed about +3.5 to +4.1 ppm.

That is the signature of a model keying on sequence identity. The embedding tells it which protein it is looking at, and with only eight training proteins the cheapest way to cut the training loss is to learn a per-protein correction. Nitrogen is the most exposed to this: its referencing varies between BMRB entries, so an entry-specific offset is real signal in training and pure noise anywhere else. Faced with an unseen sequence, the model extrapolates such a correction from sequence similarity, and homologous proteins inherit the same wrong one.

The CB gain is the counterpart: CB depends strongly on residue type and χ₁ rotamer preference, which is exactly the local chemistry a language model represents well, and it is largely immune to per-entry referencing.

### What Was Tried

Both obvious mitigations failed to change the conclusion (seed 42):

| Variant | N | CA | CB |
|---|---|---|---|
| Control | 4.19 | 1.55 | 2.42 |
| ESM-2 35M | 5.01 | 1.83 | 2.16 |
| ESM-2 35M, weight decay 0.05 | 4.99 | 1.74 | 2.16 |
| ESM-2 8M (320 dims) | 4.99 | 1.57 | 2.28 |

The smaller 8M model recovers CA to the control's level and keeps most of the CB gain, but N stays about 0.8 ppm worse. Since the problem is *what* the embedding lets the model key on rather than how wide it is, shrinking it and regularising it both miss the cause.

### The Real Constraint

The training set is about 1100 labelled residues from **eight** proteins. Against that, a 480-dimensional feature block is not a hard problem to overfit — it is close to unavoidable. Eight proteins cannot support learning what sequence context does to a shift, however good the representation.

This is a dataset problem rather than an architecture problem, which makes [growing the benchmark and training sets](https://github.com/elkins-lab/synth-nmr/issues/19) the prerequisite for revisiting it. Approaches not tried here, and worth trying once there are more proteins:

-   Reducing the embedding to a handful of dimensions (PCA, or a learned bottleneck) so it cannot encode protein identity.
-   Predicting a *residual* over the empirical model with the embedding available only to a deliberately low-capacity head.
-   Fitting and removing a per-entry referencing offset during training, so the model cannot profit from memorising one.

### References

-   Lin, Z. *et al.* (2023). Evolutionary-scale prediction of atomic-level protein structure with a language model. *Science* 379, 1123–1130.
-   Rives, A. *et al.* (2021). Biological structure and function emerge from scaling unsupervised learning to 250 million protein sequences. *PNAS* 118, e2016239118.
