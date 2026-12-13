"""Concatenative unit selection and SSL feature stitching."""

from neural_concat_tts.selection.costs import (
    JoinWeights,
    TargetWeights,
    compute_join_matrix,
    compute_target_costs,
)
from neural_concat_tts.selection.diphone import DiphoneSelector, DiphoneSynthesisResult
from neural_concat_tts.selection.prosody import PredictedProsody, ProsodyPredictor
from neural_concat_tts.selection.stitcher import FeatureStitcher
from neural_concat_tts.selection.viterbi import HalfPhoneViterbiSelector

__all__ = [
    "DiphoneSelector",
    "DiphoneSynthesisResult",
    "FeatureStitcher",
    "HalfPhoneViterbiSelector",
    "JoinWeights",
    "PredictedProsody",
    "ProsodyPredictor",
    "TargetWeights",
    "compute_join_matrix",
    "compute_target_costs",
]
