"""
Train the NeuralShiftPredictor on experimental BMRB chemical shifts.

Data pipeline:
  1. Download the TRAINING_PAIRS structures and their BMRB entries.
  2. Align each BMRB entity to its structure and reject any pair below the
     identity/coverage thresholds, so labels cannot be attached to the
     wrong protein.
  3. Compute ΔCS = experimental shift − random coil baseline  (targets).
  4. Build 74-dim feature vectors via build_residue_features().
  5. Train MLP with MSELoss, AdamW, CosineAnnealingLR.
  6. Evaluate: report per-nucleus RMSE on held-out set.
  7. Save checkpoint.

Usage
-----
  # Full training (all defaults; reproducible for a given --random-state):
  python scripts/train_neural_shifts.py

  # Quick dry-run:
  python scripts/train_neural_shifts.py --epochs 20

Note that the held-out RMSE this script prints is optimistic: the split is
over residues, so the same proteins appear in both halves. Use
scripts/benchmark_bmrb.py, whose proteins are disjoint from TRAINING_PAIRS,
to measure accuracy.

Output
------
  synth_nmr/models/neural_shifts_v1.pt   (or the path given by --output)
"""

import argparse
import logging
import os
import sys
import time

import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# Nucleus output ordering — must match neural_shifts.py
NUCLEUS_ORDER = ["HA", "CA", "CB", "C", "N", "H"]


# ---------------------------------------------------------------------------
# Dataset building
# ---------------------------------------------------------------------------


def build_dataset(dataset_pairs: list, embedder=None):
    """
    Build (X, y) arrays from a list of (AtomArray, ExperimentalShifts) pairs.

    X : [N_residues_total, 74 (+ embedding width)]  — feature vectors
    y : [N_residues_total,  6]  — ΔCS targets (experimental − random coil)

    Returns (X, y) as float32 numpy arrays, and the count of successfully
    processed residues.
    """
    import biotite.structure as struc

    from synth_nmr.chemical_shifts import RANDOM_COIL_SHIFTS
    from synth_nmr.neural_shifts import NUCLEUS_ORDER, build_residue_features

    X_list, y_list = [], []
    valid_residue_count = 0

    for idx, (struct, exp_shifts) in enumerate(dataset_pairs):
        try:
            # The embedding is built from the sequence, which filter_amino_acids
            # has already reduced to the same residues as the features, so the
            # two line up row for row.
            embedding = None if embedder is None else embedder(struct)
            X = build_residue_features(struct, embedding=embedding)

            # Residue starts must come from the SAME filtered structure that
            # build_residue_features used: it calls filter_amino_acids first,
            # so a water, ligand or modified residue standing before a protein
            # residue would otherwise pair each later feature row with the
            # wrong residue's shifts, and run off the end of X.
            protein = struct[struc.filter_amino_acids(struct)]
            res_starts = struc.get_residue_starts(protein)
            if len(res_starts) != len(X):
                raise RuntimeError(
                    f"{len(X)} feature rows for {len(res_starts)} amino-acid residues"
                )

            # We pre-allocate X and y, but might not use all rows if a residue lacks shifts
            X_valid = []
            y_valid = []

            for i, start in enumerate(res_starts):
                res_id = int(protein.res_id[start])
                res_name = protein.res_name[start]

                emp_atoms = exp_shifts.get(res_id, {})
                rc = RANDOM_COIL_SHIFTS.get(res_name, {})

                # Only include this residue if it has at least one experimental shift
                if not emp_atoms:
                    continue

                y_row = np.zeros(len(NUCLEUS_ORDER), dtype=np.float32)
                has_valid_nucleus = False

                for j, nuc in enumerate(NUCLEUS_ORDER):
                    if nuc in emp_atoms and rc.get(nuc, 0.0) > 0:
                        has_valid_nucleus = True
                        y_row[j] = emp_atoms[nuc] - rc[nuc]

                if has_valid_nucleus:
                    X_valid.append(X[i])
                    y_valid.append(y_row)
                    valid_residue_count += 1

            if len(X_valid) > 0:
                X_list.append(np.array(X_valid, dtype=np.float32))
                y_list.append(np.array(y_valid, dtype=np.float32))

        except Exception as e:
            # Logged at ERROR, not WARNING: dropping a structure silently
            # shrinks the training set, and with only a handful of proteins
            # that is a result-changing loss rather than a detail.
            logger.error(
                "Dataset build: SKIPPING structure %d, it contributes no training data: %s",
                idx,
                e,
                exc_info=True,
            )

    if not X_list:
        raise RuntimeError("No structures could be processed for the dataset.")

    X_all = np.vstack(X_list)
    y_all = np.vstack(y_list)
    logger.info(
        "Dataset: %d valid residues with assignments, X=%s, y=%s",
        valid_residue_count,
        X_all.shape,
        y_all.shape,
    )
    return X_all, y_all


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------


def train(
    X_train,
    y_train,
    X_test,
    y_test,
    epochs: int = 100,
    hidden_dims=(128, 64, 32),
    batch_size: int = 64,
    lr: float = 1e-3,
    random_state: int = 42,
    weight_decay: float = 1e-4,
):
    """
    Train the MLP and return the trained model.

    Loss:  MSELoss (mean squared error in ppm²).
    Opt:   AdamW with weight_decay=1e-4 for regularisation.
    Sched: CosineAnnealingLR — gradually reduces the learning rate from lr
           to lr/100, helping the model converge stably in the final epochs.
    """
    import torch
    import torch.nn as nn

    from synth_nmr.neural_shifts import _make_mlp

    # Seed torch as well as the train/test split: without this, weight
    # initialisation and batch shuffling are unseeded, so the same command
    # produces a different checkpoint every run and a published checkpoint
    # cannot be reproduced.
    torch.manual_seed(random_state)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Training device: %s", device)

    X_tr = torch.tensor(X_train, dtype=torch.float32, device=device)
    y_tr = torch.tensor(y_train, dtype=torch.float32, device=device)
    X_te = torch.tensor(X_test, dtype=torch.float32, device=device)
    y_te = torch.tensor(y_test, dtype=torch.float32, device=device)

    model = _make_mlp(hidden_dims=hidden_dims, n_features=X_train.shape[1]).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info("Model: %d trainable parameters", n_params)

    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=lr / 100
    )

    n_train = len(X_tr)
    log_every = max(1, epochs // 10)

    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        # Mini-batch training — shuffle indices for each epoch
        perm = torch.randperm(n_train, device=device)
        epoch_loss = 0.0
        n_batches = 0

        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            pred = model(X_tr[idx])
            loss = criterion(pred, y_tr[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1

        scheduler.step()

        if epoch % log_every == 0:
            model.eval()
            with torch.no_grad():
                test_mse = criterion(model(X_te), y_te).item()
            logger.info(
                "Epoch %4d/%d | train MSE=%.4f | test MSE=%.4f | lr=%.2e",
                epoch,
                epochs,
                epoch_loss / max(1, n_batches),
                test_mse,
                scheduler.get_last_lr()[0],
            )

    elapsed = time.perf_counter() - t0
    logger.info("Training complete in %.1f s", elapsed)
    model.eval()
    return model.cpu()


# ---------------------------------------------------------------------------
# Per-nucleus RMSE evaluation
# ---------------------------------------------------------------------------


def evaluate(model, X_test, y_test):
    """Print per-nucleus RMSE on the test set."""
    import torch

    from synth_nmr.neural_shifts import NUCLEUS_ORDER

    with torch.no_grad():
        pred = model(torch.tensor(X_test, dtype=torch.float32))
    pred_np = pred.numpy()

    print("\n" + "=" * 50)
    print("  Per-nucleus RMSE on held-out test set")
    print("=" * 50)
    for j, nuc in enumerate(NUCLEUS_ORDER):
        rmse = float(np.sqrt(np.mean((pred_np[:, j] - y_test[:, j]) ** 2)))
        print(f"  {nuc:<4}  RMSE = {rmse:.3f} ppm")
    total_rmse = float(np.sqrt(np.mean((pred_np - y_test) ** 2)))
    print(f"\n  Overall RMSE = {total_rmse:.3f} ppm")
    print("=" * 50)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Train NeuralShiftPredictor on experimental BMRB/PDB reference pairs"
    )
    # Training hyperparameters
    parser.add_argument("--epochs", type=int, default=200, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=64, help="Mini-batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial learning rate")
    parser.add_argument("--test-size", type=float, default=0.2, help="Held-out fraction")
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay")
    parser.add_argument(
        "--embedding-model",
        type=str,
        default=None,
        help=(
            "Append per-residue ESM-2 features from this checkpoint "
            "(e.g. esm2_t12_35M_UR50D). Needs: pip install synth-nmr[embeddings]"
        ),
    )
    parser.add_argument(
        "--output",
        type=str,
        default=os.path.join(
            os.path.dirname(__file__), "..", "synth_nmr", "models", "neural_shifts_v1.pt"
        ),
        help="Output checkpoint path",
    )
    args = parser.parse_args()

    import importlib.util

    if importlib.util.find_spec("torch") is None:
        print("ERROR: torch is required. Install with: pip install synth-nmr[ml]")
        sys.exit(1)

    from sklearn.model_selection import train_test_split

    from synth_nmr.data_pipeline import load_matched_dataset

    # 1 — Load structures and experimental BMRB shifts
    logger.info("Initializing experimental data pipeline...")
    dataset_pairs = load_matched_dataset(data_dir="data")

    if not dataset_pairs:
        print("ERROR: No experimental structures available for training.")
        sys.exit(1)

    # 2 — Build feature/label dataset
    embedder = None
    if args.embedding_model:
        from synth_nmr.embeddings import cached_embedder, embedding_dim

        logger.info(
            "Appending %d-dim %s embeddings to the 74 structural features",
            embedding_dim(args.embedding_model),
            args.embedding_model,
        )
        embedder = cached_embedder(args.embedding_model)
    X, y = build_dataset(dataset_pairs, embedder=embedder)

    # 3 — Train/test split (stratify not needed for regression)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.random_state
    )
    logger.info("Split: %d train / %d test residues", len(X_train), len(X_test))

    # 4 — Train
    model = train(
        X_train,
        y_train,
        X_test,
        y_test,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        random_state=args.random_state,
        weight_decay=args.weight_decay,
    )

    # 5 — Evaluate
    evaluate(model, X_test, y_test)

    # 6 — Save via NeuralShiftPredictor.save() so checkpoint is self-describing
    from synth_nmr.neural_shifts import NeuralShiftPredictor

    predictor = NeuralShiftPredictor.__new__(NeuralShiftPredictor)
    predictor.hidden_dims = (128, 64, 32)
    # train() above builds an MLP via _make_mlp, so the checkpoint has to record
    # that: NeuralShiftPredictor defaults to "gnn", and loading an MLP state dict
    # into a GNN fails. save() reads this attribute, so without it the script
    # cannot write a checkpoint at all.
    predictor.model_type = "mlp"
    predictor.embedding_model = args.embedding_model
    predictor.embedding_cache_dir = None
    # The true input width, which save() records so load() rebuilds the model
    # at the same size and refuses a checkpoint whose metadata disagrees.
    predictor.n_features = X.shape[1]
    predictor.model = model
    predictor._model_path = None

    output_path = os.path.normpath(args.output)
    predictor.save(output_path)
    print(f"\nCheckpoint saved to: {output_path}")
    print("Load with: NeuralShiftPredictor(model_path='<path>')")


if __name__ == "__main__":
    main()
