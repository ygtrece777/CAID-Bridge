"""CAID-Bridge R7 frozen score for batches of 128-token passages."""
import numpy as np

def combine(terms, passage_scores):
    familiarity = np.asarray(terms["Familiar"], dtype=np.float64)
    local_gain = np.asarray(terms["LocalIRM"], dtype=np.float64)
    repeat = np.asarray(terms["Telescope"], dtype=np.float64)
    passage = np.asarray(passage_scores, dtype=np.float64)
    if familiarity.ndim != 2 or familiarity.shape[1] != 126:
        raise ValueError("Expected 126 target positions per passage")
    if not (local_gain.shape == repeat.shape == familiarity.shape and passage.shape == familiarity.shape[:1]):
        raise ValueError("Misaligned score components")
    positions = np.arange(1, 127)
    cuts = np.arange(8, 64)[:, None]
    scaling = 2 * np.sqrt(cuts * (126 - cuts)) / 126
    weights = (scaling * np.where(positions <= cuts, -1 / cuts, 1 / (126 - cuts))).mean(axis=0)
    contrast = (familiarity + local_gain) @ weights
    telescope = repeat.mean(axis=1)
    result = dict(S=passage, T=telescope, M=contrast, F=2*passage+telescope+contrast)
    if not all(np.isfinite(scores).all() for scores in result.values()):
        raise ValueError("Nonfinite detector score")
    return result
