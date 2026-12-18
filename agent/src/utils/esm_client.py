import gc

try:
    import torch
    from transformers import AutoTokenizer, EsmForProteinFolding
    _ESM_AVAILABLE = True
except Exception:
    # ESMFold dependencies are not available; disable this tool gracefully.
    torch = None  # type: ignore[assignment]
    AutoTokenizer = None  # type: ignore[assignment]
    EsmForProteinFolding = None  # type: ignore[assignment]
    _ESM_AVAILABLE = False

# Global model cache to avoid reloading
_MODEL = None
_TOKENIZER = None

def get_model_and_tokenizer():
    global _MODEL, _TOKENIZER
    if not _ESM_AVAILABLE:
        raise RuntimeError("ESMFold is currently disabled or not available in this environment.")
    if _MODEL is None:
        print("Loading ESMFold model from Hugging Face (facebook/esmfold_v1)...")
        import logging
        _hf_logger = logging.getLogger("transformers")
        _prev_level = _hf_logger.level
        _hf_logger.setLevel(logging.ERROR)
        try:
            _TOKENIZER = AutoTokenizer.from_pretrained("facebook/esmfold_v1")
            _MODEL = EsmForProteinFolding.from_pretrained("facebook/esmfold_v1")
        finally:
            _hf_logger.setLevel(_prev_level)
        
        if torch.cuda.is_available():
            _MODEL = _MODEL.cuda()
        _MODEL.eval() 
    return _MODEL, _TOKENIZER

def predict_structure(sequence: str) -> str:
    """
    Predict structure using local ESMFold (Hugging Face).
    Returns PDB content as string.
    """
    if not _ESM_AVAILABLE:
        # ESMFold backend is not usable; caller should handle this case.
        return None

    try:
        model, _ = get_model_and_tokenizer()

        print(f"Running Local ESMFold prediction for sequence length {len(sequence)}...")

        with torch.no_grad():
            from transformers.models.esm.openfold_utils.protein import to_pdb, Protein as OFProtein
            from transformers.models.esm.openfold_utils.feats import atom14_to_atom37

            # infer_pdb takes a string sequence
            pdb_output = model.infer_pdb(sequence)

        return pdb_output
    except Exception as e:
        print(f"Local ESMFold Error: {e}")
        # Clean up memory on failure
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return None
