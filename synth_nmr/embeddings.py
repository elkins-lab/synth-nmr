"""Pre-trained protein language model (ESM-2) embeddings as model features."""

# EDUCATIONAL NOTE - Why a Language Model Embedding:
# ==================================================
# build_residue_features() in neural_shifts.py describes a residue with 74
# hand-designed numbers: which amino acid it is, its backbone dihedrals, how
# buried it is, its secondary structure, and the identity of its two sequence
# neighbours. Every one of those was chosen by a human who knew what influences
# a chemical shift.
#
# A protein language model takes a different route. ESM-2 (Lin et al., Science
# 2023) was trained on ~65 million sequences with a masked-token objective:
# hide a residue and predict it from the rest of the sequence. To do that well
# it has to learn which positions are conserved, which co-vary (a signal of
# spatial contact), and what structural context a local motif implies. The
# internal representation it builds for each residue is a dense vector that
# carries this sequence context.
#
# For chemical shifts the appeal is specific: the 74 features see only the two
# adjacent residues, so anything longer-range in SEQUENCE is invisible to them,
# even though the structure-derived features capture spatial neighbours. An
# embedding carries the whole chain's context into each residue's vector.
#
# The catch is sample size. These vectors are 320 to 1280 numbers wide, while
# the training set here is roughly 1100 labelled residues from 8 proteins. That
# is far too little to fit a model of that width without overfitting, which is
# why the embedding is optional and why its value has to be measured on
# held-out proteins rather than assumed.

import hashlib
import logging
import os
from typing import Any, Dict, List, Optional, Tuple, cast

import numpy as np

logger = logging.getLogger(__name__)

#: ESM-2 checkpoints and the width of the per-residue vector each produces.
#: The names are Hugging Face model IDs under the ``facebook/`` namespace.
#: Larger models are better representations but much larger downloads: 8M is
#: about 30 MB, 650M about 2.5 GB.
ESM2_MODELS: Dict[str, int] = {
    "esm2_t6_8M_UR50D": 320,
    "esm2_t12_35M_UR50D": 480,
    "esm2_t30_150M_UR50D": 640,
    "esm2_t33_650M_UR50D": 1280,
}

#: Default checkpoint. The 35M model is a compromise: small enough to download
#: in seconds and to pair with a small training set, large enough to be a real
#: language model rather than a toy.
DEFAULT_ESM2_MODEL = "esm2_t12_35M_UR50D"

# ESM-2 was trained with a 1024-token context, two of which are the start and
# end tokens, so at most this many residues go through in one pass.
_MAX_RESIDUES_PER_PASS = 1022

# Residues of overlap between consecutive windows for a chain too long for one
# pass. Only the middle of each window is kept, so every residue is embedded
# with at least this much context on the side that was cut.
_WINDOW_OVERLAP = 256


def embedding_dim(model_name: str = DEFAULT_ESM2_MODEL) -> int:
    """
    Width of the per-residue vector produced by an ESM-2 checkpoint.

    Parameters
    ----------
    model_name : str
        An ESM-2 checkpoint name, with or without the ``facebook/`` prefix.

    Returns
    -------
    int
        The embedding width.

    Raises
    ------
    ValueError
        If the checkpoint is not one of :data:`ESM2_MODELS`.
    """
    short = model_name.split("/")[-1]
    if short not in ESM2_MODELS:
        raise ValueError(
            f"Unknown ESM-2 checkpoint {model_name!r}. Known: {sorted(ESM2_MODELS)}. "
            "Pass one of these, or add its width to ESM2_MODELS."
        )
    return ESM2_MODELS[short]


def default_cache_dir() -> str:
    """
    Directory where computed embeddings are cached, honouring ``XDG_CACHE_HOME``.

    Embeddings are deterministic for a given sequence and checkpoint, so they
    are cached across runs. Recomputing them every epoch would dominate
    training time: a forward pass costs far more than the gradient step that
    consumes it.
    """
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "synth-nmr", "embeddings")


def structure_sequence(structure: Any) -> str:
    """
    One-letter amino acid sequence of a structure, in residue order.

    Uses the same residue ordering as
    :func:`synth_nmr.neural_shifts.build_residue_features`, so row *i* of an
    embedding matrix corresponds to row *i* of the feature matrix. Residues
    whose name is not a standard amino acid become ``X``, which ESM-2 accepts
    as its unknown-residue token.

    Parameters
    ----------
    structure : struc.AtomArray
        The structure to read. Non-amino-acid atoms are filtered out first.

    Returns
    -------
    str
        The sequence, empty if the structure holds no amino acids.
    """
    import biotite.structure as struc

    from .data_pipeline import _one_letter_code
    from .neural_shifts import _AA_ALIASES

    protein_mask: np.ndarray = struc.filter_amino_acids(structure)
    structure = structure[protein_mask]
    if structure.array_length() == 0:
        return ""
    res_starts: np.ndarray = struc.get_residue_starts(structure)

    def _code(res_name: str) -> str:
        # Mirror the alias handling of the hand-designed features (HID/HIE/HIP
        # to HIS, CYX to CYS). biotite's filter_amino_acids drops those names
        # before either path sees them, so today this changes nothing; it is
        # here so the two feature blocks keep describing a residue the same
        # way if that filter ever admits them.
        return _one_letter_code(_AA_ALIASES.get(res_name, res_name))

    return "".join(_code(str(structure.res_name[s])) for s in res_starts)


def _resolve_repo(model_name: str) -> str:
    """
    Full Hugging Face repo id for a checkpoint name.

    A bare name such as ``esm2_t6_8M_UR50D`` means facebook's release of it.
    A name that already carries an owner is left alone, so a fine-tuned fork
    can be used.
    """
    return model_name if "/" in model_name else f"facebook/{model_name}"


def _cache_path(sequence: str, model_name: str, cache_dir: str) -> str:
    """
    Path of the cache entry for one sequence and checkpoint.

    The file name is a hash of the sequence, since sequences are too long to
    be file names and a hash collision is not a practical concern here. The
    checkpoint is a directory rather than part of the hash, so a cache for one
    model can be inspected or deleted on its own.

    The directory carries the whole repo id, owner included. Keying on the
    bare name would let a fine-tuned ``myorg/esm2_t6_8M_UR50D`` read
    facebook's vectors out of the cache: the width matches, so the shape guard
    in embed_sequence would not notice, and the wrong embedding would be
    returned in silence.
    """
    digest = hashlib.sha256(sequence.encode("ascii")).hexdigest()[:32]
    directory = _resolve_repo(model_name).replace("/", "__")
    return os.path.join(cache_dir, directory, f"{digest}.npy")


def _load_model(model_name: str) -> Tuple[Any, Any]:
    """
    Load an ESM-2 checkpoint and its tokenizer, downloading on first use.

    Raises ImportError with installation instructions if ``transformers`` is
    absent, which is the common case: the dependency is optional.
    """
    try:
        # torch is imported only to check it is installed, so that a missing
        # one is reported with the same instructions rather than as a bare
        # ImportError from the first tensor call.
        import torch  # noqa: F401
        from transformers import AutoTokenizer, EsmModel
    except ImportError as exc:
        raise ImportError(
            "ESM-2 embeddings need torch and transformers. "
            'Install with: pip install "synth-nmr[embeddings]"'
        ) from exc

    repo = _resolve_repo(model_name)
    logger.info("Loading ESM-2 checkpoint %s (downloads on first use)", repo)
    tokenizer = AutoTokenizer.from_pretrained(repo)
    # add_pooling_layer=False: the pooler is a whole-sequence head that the
    # released checkpoints do not contain, so transformers would initialise it
    # randomly and warn. Per-residue work never touches it.
    model = EsmModel.from_pretrained(repo, add_pooling_layer=False)
    model.eval()
    # Inference only: no gradients flow into the language model, which is used
    # as a frozen feature extractor rather than fine-tuned.
    # Freeze per parameter rather than through the global autograd flag: the
    # caller may be inside torch.no_grad(), or may be mid-training with
    # gradients needed elsewhere, and this function must not change either.
    for param in model.parameters():
        param.requires_grad_(False)
    return tokenizer, model


def _windows(n_residues: int) -> List[Tuple[int, int, int, int]]:
    """
    Split a chain into windows that fit the model's context.

    Returns ``(start, end, keep_start, keep_end)`` per window, in residue
    indices: the model sees ``[start, end)`` and the rows kept from its output
    are ``[keep_start, keep_end)``. Only the middle of an overlapping window is
    kept, so no residue is embedded from a window where it sat at the very edge
    with no context on one side.
    """
    if n_residues <= _MAX_RESIDUES_PER_PASS:
        return [(0, n_residues, 0, n_residues)]

    step = _MAX_RESIDUES_PER_PASS - _WINDOW_OVERLAP
    windows: List[Tuple[int, int, int, int]] = []
    start = 0
    while start < n_residues:
        end = min(start + _MAX_RESIDUES_PER_PASS, n_residues)
        # Keep from half the overlap in, except at the chain's true ends.
        keep_start = start if start == 0 else start + _WINDOW_OVERLAP // 2
        keep_end = end if end == n_residues else end - _WINDOW_OVERLAP // 2
        windows.append((start, end, keep_start, keep_end))
        if end == n_residues:
            break
        start += step
    return windows


def embed_sequence(
    sequence: str,
    model_name: str = DEFAULT_ESM2_MODEL,
    cache_dir: Optional[str] = None,
    use_cache: bool = True,
) -> np.ndarray:
    """
    Per-residue ESM-2 embedding of one sequence.

    Parameters
    ----------
    sequence : str
        One-letter amino acid sequence. ``X`` is accepted for unknown residues.
    model_name : str, optional
        ESM-2 checkpoint, one of :data:`ESM2_MODELS`. Default
        :data:`DEFAULT_ESM2_MODEL`.
    cache_dir : str, optional
        Where to cache results. Default :func:`default_cache_dir`.
    use_cache : bool, optional
        Whether to read and write the cache. Default True.

    Returns
    -------
    np.ndarray
        float32 array of shape ``[len(sequence), embedding_dim(model_name)]``,
        taken from the checkpoint's last hidden layer with the start and end
        tokens removed.

    Raises
    ------
    ImportError
        If ``transformers`` is not installed.
    ValueError
        If the checkpoint is unknown.
    """
    dim = embedding_dim(model_name)
    if not sequence:
        return np.zeros((0, dim), dtype=np.float32)

    cache_dir = cache_dir or default_cache_dir()
    path = _cache_path(sequence, model_name, cache_dir)
    if use_cache and os.path.exists(path):
        cached: np.ndarray = np.load(path)
        # A stale file from an earlier model or code version is replaced
        # rather than trusted: a silently wrong feature width would surface
        # much later as a confusing shape error during training.
        if cached.shape == (len(sequence), dim):
            logger.debug("Embedding cache hit: %s", path)
            return cached.astype(np.float32, copy=False)
        logger.warning("Ignoring cache entry %s with unexpected shape %s", path, cached.shape)

    # Load first: _load_model reports a missing dependency with instructions,
    # which a bare `import torch` here would pre-empt.
    tokenizer, model = _load_model(model_name)

    import torch

    out = np.zeros((len(sequence), dim), dtype=np.float32)

    for start, end, keep_start, keep_end in _windows(len(sequence)):
        # The tokenizer expects residues separated by nothing and adds the
        # start/end tokens itself.
        tokens = tokenizer(sequence[start:end], return_tensors="pt")
        with torch.no_grad():
            hidden = model(**tokens).last_hidden_state[0]
        # Strip the leading start token and the trailing end token, leaving
        # one row per residue of the window.
        residue_rows = hidden[1 : 1 + (end - start)].numpy()
        out[keep_start:keep_end] = residue_rows[keep_start - start : keep_end - start]

    if use_cache:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.save(path, out)
        logger.debug("Cached embedding to %s", path)
    return out


def embed_structure(
    structure: Any,
    model_name: str = DEFAULT_ESM2_MODEL,
    cache_dir: Optional[str] = None,
    use_cache: bool = True,
) -> np.ndarray:
    """
    Per-residue ESM-2 embedding of a structure's sequence.

    A convenience wrapper that reads the sequence with
    :func:`structure_sequence` and embeds it. The returned rows line up with
    the rows of :func:`synth_nmr.neural_shifts.build_residue_features` for the
    same structure.

    Parameters
    ----------
    structure : struc.AtomArray
        The structure to embed.
    model_name : str, optional
        ESM-2 checkpoint. Default :data:`DEFAULT_ESM2_MODEL`.
    cache_dir : str, optional
        Where to cache results. Default :func:`default_cache_dir`.
    use_cache : bool, optional
        Whether to read and write the cache. Default True.

    Returns
    -------
    np.ndarray
        float32 array of shape ``[n_residues, embedding_dim(model_name)]``.
    """
    return embed_sequence(
        structure_sequence(structure),
        model_name=model_name,
        cache_dir=cache_dir,
        use_cache=use_cache,
    )


def cached_embedder(
    model_name: str = DEFAULT_ESM2_MODEL,
    cache_dir: Optional[str] = None,
    use_cache: bool = True,
) -> Any:
    """
    Return a function that embeds a structure, memoised in this process.

    The disk cache already avoids recomputing a forward pass, but it still
    costs a file read and a model load per call. Training touches the same
    handful of structures every epoch, so an in-memory layer on top is worth
    having.

    Returns
    -------
    Callable[[Any], np.ndarray]
        A function from structure to embedding matrix.
    """
    memo: Dict[str, np.ndarray] = {}

    def embed(structure: Any) -> np.ndarray:
        sequence = structure_sequence(structure)
        if sequence not in memo:
            memo[sequence] = embed_sequence(
                sequence, model_name=model_name, cache_dir=cache_dir, use_cache=use_cache
            )
        return cast(np.ndarray, memo[sequence])

    return embed
