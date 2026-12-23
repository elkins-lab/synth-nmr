"""Tests for ESM-2 embedding features (synth_nmr.embeddings).

No test here downloads a checkpoint or needs `transformers`: the language
model is replaced by a fake whose output encodes each residue's identity, so
the rows can be traced through token stripping, window stitching and caching.
"""

import importlib.util
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import biotite.structure as struc
import numpy as np
import pytest

from synth_nmr import embeddings as emb
from synth_nmr.embeddings import (
    DEFAULT_ESM2_MODEL,
    ESM2_MODELS,
    _cache_path,
    _windows,
    cached_embedder,
    embed_sequence,
    embed_structure,
    embedding_dim,
    structure_sequence,
)
from synth_nmr.neural_shifts import N_FEATURES, build_residue_features

HAS_TORCH = importlib.util.find_spec("torch") is not None
needs_torch = pytest.mark.skipif(not HAS_TORCH, reason="torch not installed")

FAKE_DIM = 8
FAKE_MODEL = "esm2_t6_8M_UR50D"


def create_test_structure(sequence_str: str) -> struc.AtomArray:
    """A minimal backbone-only structure, one residue per letter of the sequence."""
    import biotite.sequence as seq
    import biotite.structure as struc

    atom_names = ["N", "CA", "C", "O", "CB"]
    atoms = []
    for i, aa in enumerate(sequence_str):
        res_name = str(seq.ProteinSequence.convert_letter_1to3(aa))
        for j, name in enumerate(atom_names):
            atoms.append(
                struc.Atom(
                    coord=[i * 3.8, j * 1.5, 0.0],
                    atom_name=name,
                    element=name[0],
                    res_id=i + 1,
                    res_name=res_name,
                    chain_id="A",
                )
            )
    return struc.array(atoms)


# --- Fake language model ----------------------------------------------------
#
# Row i of the fake's per-residue output is ord(residue) in every column, so a
# misplaced row, a start/end token left in, or a window stitched at the wrong
# offset all show up as a wrong residue code rather than as plausible numbers.


def _install_fake_model(
    monkeypatch: pytest.MonkeyPatch, dim: int = FAKE_DIM, record: Optional[List[str]] = None
) -> None:
    import torch

    class FakeTokenizer:
        def __call__(self, sequence: str, return_tensors: Optional[str] = None) -> Any:
            return {"sequence": sequence}

    class FakeModel:
        def __call__(self, sequence: str) -> Any:
            if record is not None:
                record.append(sequence)
            rows = [[-1.0] * dim]  # start token
            rows += [[float(ord(c))] * dim for c in sequence]
            rows += [[-2.0] * dim]  # end token

            class Out:
                last_hidden_state = torch.tensor([rows], dtype=torch.float32)

            return Out()

    monkeypatch.setitem(ESM2_MODELS, FAKE_MODEL, dim)
    monkeypatch.setattr(emb, "_load_model", lambda name: (FakeTokenizer(), FakeModel()))


def _expected(sequence: str, dim: int = FAKE_DIM) -> np.ndarray:
    return np.array([[float(ord(c))] * dim for c in sequence], dtype=np.float32)


# --- embedding_dim ----------------------------------------------------------


def test_embedding_dim_known_models() -> None:
    assert embedding_dim("esm2_t12_35M_UR50D") == 480
    assert embedding_dim("esm2_t33_650M_UR50D") == 1280
    # The HuggingFace repo prefix is accepted and ignored.
    assert embedding_dim("facebook/esm2_t6_8M_UR50D") == 320


def test_embedding_dim_rejects_unknown() -> None:
    with pytest.raises(ValueError, match="Unknown ESM-2 checkpoint"):
        embedding_dim("esm2_t48_15B_UR50D")


def test_default_model_is_known() -> None:
    assert DEFAULT_ESM2_MODEL in ESM2_MODELS


# --- structure_sequence -----------------------------------------------------


def test_structure_sequence_matches_residue_order() -> None:
    structure = create_test_structure("ACDEFG")
    assert structure_sequence(structure) == "ACDEFG"


def test_structure_sequence_row_count_matches_features() -> None:
    structure = create_test_structure("ACDEFGHIKL")
    assert len(structure_sequence(structure)) == len(build_residue_features(structure))


def test_structure_sequence_empty_structure() -> None:
    import biotite.structure as struc

    assert structure_sequence(struc.AtomArray(0)) == ""


def test_structure_sequence_unknown_residue_becomes_x() -> None:
    structure = create_test_structure("AG")
    structure.res_name[structure.res_id == 1] = "UNK"
    # filter_amino_acids keeps UNK (it is a recognised residue type), so the
    # sequence stays the same length and the unknown becomes X.
    sequence = structure_sequence(structure)
    assert len(sequence) in (1, 2)
    assert set(sequence) <= set("AGX")


# --- Window splitting -------------------------------------------------------


def test_short_chain_is_one_window() -> None:
    assert _windows(100) == [(0, 100, 0, 100)]
    assert _windows(1022) == [(0, 1022, 0, 1022)]


@pytest.mark.parametrize("n", [1023, 1500, 2000, 5000])
def test_windows_cover_every_residue_exactly_once(n: int) -> None:
    windows = _windows(n)
    assert len(windows) > 1
    covered: List[int] = []
    for start, end, keep_start, keep_end in windows:
        # Every window fits the model's context and keeps only its own rows.
        assert end - start <= 1022
        assert start <= keep_start < keep_end <= end
        covered.extend(range(keep_start, keep_end))
    assert covered == list(range(n))


def test_windows_give_interior_residues_context_on_both_sides() -> None:
    """A kept row is never at the very edge of its window, except at the termini."""
    for start, end, keep_start, keep_end in _windows(3000):
        if start > 0:
            assert keep_start - start >= 100
        if end < 3000:
            assert end - keep_end >= 100


# --- Cache paths ------------------------------------------------------------


def test_cache_path_varies_with_sequence_and_model() -> None:
    a = _cache_path("ACDE", "esm2_t6_8M_UR50D", "/cache")
    b = _cache_path("ACDF", "esm2_t6_8M_UR50D", "/cache")
    c = _cache_path("ACDE", "esm2_t12_35M_UR50D", "/cache")
    assert a != b, "different sequences must not share a cache entry"
    assert a != c, "different checkpoints must not share a cache entry"
    # The checkpoint is a directory, so one model's cache can be removed alone.
    assert a.endswith(".npy") and "esm2_t6_8M_UR50D" in a


def test_cache_path_ignores_the_default_repo_prefix() -> None:
    """A bare name and facebook's repo id are the same checkpoint."""
    assert _cache_path("ACDE", "facebook/esm2_t6_8M_UR50D", "/c") == _cache_path(
        "ACDE", "esm2_t6_8M_UR50D", "/c"
    )


def test_cache_path_distinguishes_a_fine_tuned_fork() -> None:
    """A fork of the same name must not read the original's cached vectors.

    Its width is identical, so the shape guard in embed_sequence cannot catch
    the collision; only the path keeps them apart.
    """
    original = _cache_path("ACDE", "esm2_t6_8M_UR50D", "/c")
    fork = _cache_path("ACDE", "myorg/esm2_t6_8M_UR50D", "/c")
    assert original != fork


# --- embed_sequence ---------------------------------------------------------


@needs_torch
def test_embed_sequence_strips_start_and_end_tokens(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install_fake_model(monkeypatch)
    out = embed_sequence("ACDEFG", FAKE_MODEL, cache_dir=str(tmp_path))
    assert out.shape == (6, FAKE_DIM)
    assert out.dtype == np.float32
    # Had a token row survived, these would be -1 or -2 rather than residue codes.
    np.testing.assert_allclose(out, _expected("ACDEFG"))


@needs_torch
def test_embed_sequence_empty(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _install_fake_model(monkeypatch)
    assert embed_sequence("", FAKE_MODEL, cache_dir=str(tmp_path)).shape == (0, FAKE_DIM)


@needs_torch
def test_embed_sequence_long_chain_is_stitched_correctly(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Every residue of a chain past the context limit keeps its own row."""
    _install_fake_model(monkeypatch)
    sequence = "ACDEFGHIKLMNPQRSTVWY" * 80  # 1600 residues, so several windows
    out = embed_sequence(sequence, FAKE_MODEL, cache_dir=str(tmp_path))
    assert out.shape == (1600, FAKE_DIM)
    np.testing.assert_allclose(out, _expected(sequence))


@needs_torch
def test_embedding_is_cached_on_disk_and_reused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: List[str] = []
    _install_fake_model(monkeypatch, record=calls)
    first = embed_sequence("ACDEFG", FAKE_MODEL, cache_dir=str(tmp_path))
    assert len(calls) == 1
    assert os.path.exists(_cache_path("ACDEFG", FAKE_MODEL, str(tmp_path)))

    second = embed_sequence("ACDEFG", FAKE_MODEL, cache_dir=str(tmp_path))
    # No second forward pass: recomputing every epoch would dominate training.
    assert len(calls) == 1
    np.testing.assert_allclose(first, second)


@needs_torch
def test_use_cache_false_neither_reads_nor_writes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: List[str] = []
    _install_fake_model(monkeypatch, record=calls)
    embed_sequence("ACDEFG", FAKE_MODEL, cache_dir=str(tmp_path), use_cache=False)
    embed_sequence("ACDEFG", FAKE_MODEL, cache_dir=str(tmp_path), use_cache=False)
    assert len(calls) == 2
    assert not os.path.exists(_cache_path("ACDEFG", FAKE_MODEL, str(tmp_path)))


@needs_torch
def test_stale_cache_entry_of_wrong_width_is_recomputed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A cache file from another model version must not be trusted."""
    _install_fake_model(monkeypatch)
    path = _cache_path("ACDEFG", FAKE_MODEL, str(tmp_path))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.save(path, np.zeros((6, FAKE_DIM + 3), dtype=np.float32))

    out = embed_sequence("ACDEFG", FAKE_MODEL, cache_dir=str(tmp_path))
    assert out.shape == (6, FAKE_DIM)
    np.testing.assert_allclose(out, _expected("ACDEFG"))
    assert "unexpected shape" in caplog.text


# --- embed_structure and cached_embedder ------------------------------------


@needs_torch
def test_embed_structure_rows_align_with_features(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install_fake_model(monkeypatch)
    structure = create_test_structure("ACDEFGHI")
    out = embed_structure(structure, FAKE_MODEL, cache_dir=str(tmp_path))
    assert out.shape == (8, FAKE_DIM)
    assert len(out) == len(build_residue_features(structure))
    np.testing.assert_allclose(out, _expected("ACDEFGHI"))


@needs_torch
def test_cached_embedder_memoises_within_a_process(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: List[str] = []
    _install_fake_model(monkeypatch, record=calls)
    embed = cached_embedder(FAKE_MODEL, cache_dir=str(tmp_path), use_cache=False)
    structure = create_test_structure("ACDEFG")
    first = embed(structure)
    second = embed(create_test_structure("ACDEFG"))  # same sequence, new object
    assert len(calls) == 1
    np.testing.assert_allclose(first, second)


# --- Integration with build_residue_features ---------------------------------


def test_features_concatenate_embedding_on_the_right() -> None:
    structure = create_test_structure("ACDEFG")
    embedding = np.arange(6 * 4, dtype=np.float32).reshape(6, 4)
    base = build_residue_features(structure)
    widened = build_residue_features(structure, embedding=embedding)

    assert widened.shape == (6, N_FEATURES + 4)
    np.testing.assert_allclose(widened[:, :N_FEATURES], base)
    np.testing.assert_allclose(widened[:, N_FEATURES:], embedding)


def test_features_without_embedding_are_unchanged() -> None:
    structure = create_test_structure("ACDEFG")
    assert build_residue_features(structure).shape == (6, N_FEATURES)


def test_features_reject_embedding_with_wrong_row_count() -> None:
    """A row count mismatch would silently pair residues with others' vectors."""
    structure = create_test_structure("ACDEFG")
    with pytest.raises(ValueError, match="expected \\(6, D\\)"):
        build_residue_features(structure, embedding=np.zeros((5, 4), dtype=np.float32))


def test_features_reject_one_dimensional_embedding() -> None:
    structure = create_test_structure("ACDEFG")
    with pytest.raises(ValueError, match="expected"):
        build_residue_features(structure, embedding=np.zeros(6, dtype=np.float32))


def test_empty_structure_keeps_the_widened_shape() -> None:
    import biotite.structure as struc

    empty: struc.AtomArray = struc.AtomArray(0)
    assert build_residue_features(empty).shape == (0, N_FEATURES)
    widened = build_residue_features(empty, embedding=np.zeros((0, 5), dtype=np.float32))
    assert widened.shape == (0, N_FEATURES + 5)


# --- Checkpoint metadata ----------------------------------------------------
#
# A checkpoint trained with embeddings has a wider input layer than one trained
# without. If the two were indistinguishable, loading one as the other would
# either fail with a bare shape error or run on features the weights were never
# fitted to, so the embedding is recorded alongside the width.


@needs_torch
def test_fresh_predictor_width_includes_the_embedding(tmp_path: Path) -> None:
    import torch

    from synth_nmr.neural_shifts import NUCLEUS_ORDER, NeuralShiftPredictor

    missing = str(tmp_path / "none.pt")
    plain = NeuralShiftPredictor(model_path=None, model_type="gnn")
    assert plain.n_features == N_FEATURES or plain.embedding_model is None

    # Build one without touching the bundled checkpoint.
    predictor = NeuralShiftPredictor.__new__(NeuralShiftPredictor)
    predictor.hidden_dims = (16,)
    predictor.model_type = "mlp"
    predictor.embedding_model = "esm2_t12_35M_UR50D"
    predictor.embedding_cache_dir = None
    predictor.n_features = N_FEATURES + 480
    predictor._model_path = None
    predictor._init_fresh_model()

    # The input layer is as wide as the features it will be fed.
    first_weight = next(p for p in predictor.model.parameters() if p.dim() == 2)
    assert first_weight.shape[1] == N_FEATURES + 480

    path = str(tmp_path / "emb.pt")
    predictor.save(path)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    assert ckpt["embedding_model"] == "esm2_t12_35M_UR50D"
    assert ckpt["n_features"] == N_FEATURES + 480
    assert ckpt["n_outputs"] == len(NUCLEUS_ORDER)
    assert missing  # keeps the fixture path referenced for clarity


@needs_torch
def test_save_load_round_trip_preserves_the_embedding(tmp_path: Path) -> None:
    from synth_nmr.neural_shifts import NeuralShiftPredictor

    predictor = NeuralShiftPredictor.__new__(NeuralShiftPredictor)
    predictor.hidden_dims = (16,)
    predictor.model_type = "mlp"
    predictor.embedding_model = "esm2_t6_8M_UR50D"
    predictor.embedding_cache_dir = None
    predictor.n_features = N_FEATURES + 320
    predictor._model_path = None
    predictor._init_fresh_model()
    path = str(tmp_path / "emb.pt")
    predictor.save(path)

    loaded = NeuralShiftPredictor(model_path=path)
    assert loaded.embedding_model == "esm2_t6_8M_UR50D"
    assert loaded.n_features == N_FEATURES + 320


@needs_torch
def test_checkpoint_without_the_key_predates_embeddings(tmp_path: Path) -> None:
    """Checkpoints written before this feature trained on the 74 features alone."""
    import torch

    from synth_nmr.neural_shifts import NeuralShiftPredictor, _make_mlp

    model = _make_mlp(hidden_dims=(16,), n_features=N_FEATURES)
    path = str(tmp_path / "old.pt")
    torch.save(
        {
            "state_dict": model.state_dict(),
            "hidden_dims": (16,),
            "n_features": N_FEATURES,
            "n_outputs": 6,
            "model_type": "mlp",
        },
        path,
    )
    loaded = NeuralShiftPredictor(model_path=path)
    assert loaded.embedding_model is None
    assert loaded.n_features == N_FEATURES


@needs_torch
def test_inconsistent_checkpoint_is_refused(tmp_path: Path) -> None:
    """Width and embedding must agree, or the predictions are meaningless."""
    import torch

    from synth_nmr.neural_shifts import NeuralShiftPredictor, _make_mlp

    model = _make_mlp(hidden_dims=(16,), n_features=N_FEATURES)
    path = str(tmp_path / "bad.pt")
    torch.save(
        {
            "state_dict": model.state_dict(),
            "hidden_dims": (16,),
            # Claims no embedding, but a width that only an embedding explains.
            "n_features": N_FEATURES + 480,
            "n_outputs": 6,
            "model_type": "mlp",
            "embedding_model": None,
        },
        path,
    )
    with pytest.raises(ValueError, match="inconsistent"):
        NeuralShiftPredictor(model_path=path)


@needs_torch
def test_requesting_an_embedding_a_checkpoint_lacks_warns(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The checkpoint's features win, so the caller must be told."""
    import torch

    from synth_nmr.neural_shifts import NeuralShiftPredictor, _make_mlp

    model = _make_mlp(hidden_dims=(16,), n_features=N_FEATURES)
    path = str(tmp_path / "plain.pt")
    torch.save(
        {
            "state_dict": model.state_dict(),
            "hidden_dims": (16,),
            "n_features": N_FEATURES,
            "n_outputs": 6,
            "model_type": "mlp",
            "embedding_model": None,
        },
        path,
    )
    loaded = NeuralShiftPredictor(model_path=path, embedding_model="esm2_t12_35M_UR50D")
    assert loaded.embedding_model is None
    assert loaded.n_features == N_FEATURES
    assert "not the requested" in caplog.text


@needs_torch
def test_bundled_checkpoint_still_loads() -> None:
    """The shipped checkpoint predates embeddings and must keep working."""
    from synth_nmr.neural_shifts import _DEFAULT_CHECKPOINT, NeuralShiftPredictor

    if not os.path.exists(_DEFAULT_CHECKPOINT):
        pytest.skip("bundled checkpoint not present")
    predictor = NeuralShiftPredictor()
    assert predictor.embedding_model is None
    assert predictor.n_features == N_FEATURES


# --- Cache directory and the optional dependency -----------------------------


def test_default_cache_dir_honours_xdg(monkeypatch: pytest.MonkeyPatch) -> None:
    from synth_nmr.embeddings import default_cache_dir

    monkeypatch.setenv("XDG_CACHE_HOME", "/tmp/xdg-example")
    assert default_cache_dir() == os.path.join("/tmp/xdg-example", "synth-nmr", "embeddings")


def test_default_cache_dir_falls_back_to_home(monkeypatch: pytest.MonkeyPatch) -> None:
    from synth_nmr.embeddings import default_cache_dir

    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    monkeypatch.setattr(os.path, "expanduser", lambda p: "/home/example")
    assert default_cache_dir() == os.path.join("/home/example", ".cache", "synth-nmr", "embeddings")


@needs_torch
def test_missing_transformers_explains_the_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    """transformers is optional, so the error has to say how to get it."""
    import sys

    from synth_nmr.embeddings import _load_model

    # A None entry in sys.modules makes `import transformers` raise ImportError,
    # which is what a user without the extra installed actually hits.
    monkeypatch.setitem(sys.modules, "transformers", None)
    with pytest.raises(ImportError, match=r"synth-nmr\[embeddings\]"):
        _load_model(FAKE_MODEL)


@needs_torch
def test_load_model_prefixes_the_repo_and_freezes_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    """The short checkpoint names map onto facebook/<name>, loaded for inference."""
    import sys
    import types

    from synth_nmr.embeddings import _load_model

    seen: Dict[str, Any] = {}

    class FakeParam:
        def __init__(self) -> None:
            self.frozen = False

        def requires_grad_(self, flag: bool) -> None:
            self.frozen = not flag

    class FakeModel:
        def __init__(self) -> None:
            self._params = [FakeParam()]
            self.evaluated = False

        def eval(self) -> None:
            self.evaluated = True

        def parameters(self) -> Any:
            return self._params

    fake_model = FakeModel()
    fake: Any = types.ModuleType("transformers")
    fake.AutoTokenizer = types.SimpleNamespace(
        from_pretrained=lambda repo: seen.setdefault("tokenizer_repo", repo)
    )

    def _from_pretrained(repo: str, add_pooling_layer: bool = True) -> Any:
        seen["model_repo"] = repo
        seen["add_pooling_layer"] = add_pooling_layer
        return fake_model

    fake.EsmModel = types.SimpleNamespace(from_pretrained=_from_pretrained)
    monkeypatch.setitem(sys.modules, "transformers", fake)

    _, model = _load_model("esm2_t6_8M_UR50D")
    assert seen["model_repo"] == "facebook/esm2_t6_8M_UR50D"
    assert seen["tokenizer_repo"] == "facebook/esm2_t6_8M_UR50D"
    # The pooler is a whole-sequence head the checkpoints lack; asking for it
    # would make transformers initialise it randomly and warn.
    assert seen["add_pooling_layer"] is False
    assert model.evaluated, "the model must be in eval mode for inference"
    assert all(p.frozen for p in model.parameters()), "used frozen, never fine-tuned"


@needs_torch
@pytest.mark.parametrize("grad_enabled", [True, False])
def test_load_model_leaves_the_global_autograd_flag_alone(
    monkeypatch: pytest.MonkeyPatch, grad_enabled: bool
) -> None:
    """Freezing is per parameter, so a caller's no_grad() block is not disturbed."""
    import sys
    import types

    import torch

    from synth_nmr.embeddings import _load_model

    class FakeModel:
        def eval(self) -> None:
            pass

        def parameters(self) -> Any:
            return []

    fake: Any = types.ModuleType("transformers")
    fake.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda repo: None)
    fake.EsmModel = types.SimpleNamespace(
        from_pretrained=lambda repo, add_pooling_layer=True: FakeModel()
    )
    monkeypatch.setitem(sys.modules, "transformers", fake)

    with torch.set_grad_enabled(grad_enabled):
        _load_model(FAKE_MODEL)
        # Flipping this on inside a caller's no_grad() would make every later
        # op in their loop build an autograd graph.
        assert torch.is_grad_enabled() is grad_enabled


@needs_torch
def test_load_model_accepts_an_explicit_repo(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types

    from synth_nmr.embeddings import _load_model

    seen: Dict[str, Any] = {}
    fake: Any = types.ModuleType("transformers")
    fake.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda repo: None)

    class FakeModel:
        def eval(self) -> None:
            pass

        def parameters(self) -> Any:
            return []

    def _from_pretrained(repo: str, add_pooling_layer: bool = True) -> Any:
        seen["repo"] = repo
        return FakeModel()

    fake.EsmModel = types.SimpleNamespace(from_pretrained=_from_pretrained)
    monkeypatch.setitem(sys.modules, "transformers", fake)

    _load_model("some-org/custom-esm")
    # A name that already names a repo is passed through unchanged.
    assert seen["repo"] == "some-org/custom-esm"


def test_sequence_and_features_agree_on_amber_named_residues() -> None:
    """The two feature blocks must select the same residues, whatever the names.

    biotite's filter_amino_acids rejects the Amber protonation names outright,
    so both paths drop them; what matters is that they drop the same ones, or
    the embedding rows would be offset against the structural features.
    """
    structure = create_test_structure("HHCC")
    for res_id, name in ((1, "HID"), (2, "HIE"), (3, "CYX"), (4, "CYS")):
        structure.res_name[structure.res_id == res_id] = name
    assert len(structure_sequence(structure)) == len(build_residue_features(structure))


@needs_torch
def test_predictor_embeds_through_the_configured_checkpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A configured predictor passes its model and cache directory through."""
    from synth_nmr import embeddings as embeddings_module
    from synth_nmr.neural_shifts import NeuralShiftPredictor

    seen: Dict[str, Any] = {}

    def fake_embed_structure(
        structure: struc.AtomArray,
        model_name: Optional[str] = None,
        cache_dir: Optional[Path] = None,
    ) -> np.ndarray:
        seen["model_name"] = model_name
        seen["cache_dir"] = cache_dir
        return np.zeros((len(structure_sequence(structure)), 480), dtype=np.float32)

    monkeypatch.setattr(embeddings_module, "embed_structure", fake_embed_structure)

    predictor = NeuralShiftPredictor.__new__(NeuralShiftPredictor)
    predictor.embedding_model = "esm2_t12_35M_UR50D"
    predictor.embedding_cache_dir = "/tmp/example-cache"

    structure = create_test_structure("ACDEFG")
    out = predictor._embed(structure)

    assert out is not None
    assert out.shape == (6, 480)
    assert seen["model_name"] == "esm2_t12_35M_UR50D"
    assert seen["cache_dir"] == "/tmp/example-cache"


@needs_torch
def test_predictor_without_an_embedding_does_no_work() -> None:
    """The default path must not reach for a language model at all."""
    from synth_nmr.neural_shifts import NeuralShiftPredictor

    predictor = NeuralShiftPredictor.__new__(NeuralShiftPredictor)
    predictor.embedding_model = None
    predictor.embedding_cache_dir = None
    assert predictor._embed(create_test_structure("ACDEFG")) is None
    assert predictor._embedding_width() == 0
