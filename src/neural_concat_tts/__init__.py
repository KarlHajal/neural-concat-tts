"""Concatenative speech synthesis in neural SSL representation space."""

from neural_concat_tts.frontend import EnglishG2P, TextFrontend
from neural_concat_tts.inventory import (
    DiphoneDatabase,
    DiphoneDatabaseBuilder,
    UnitDatabase,
    UnitDatabaseBuilder,
)
from neural_concat_tts.selection import (
    DiphoneSelector,
    FeatureStitcher,
    HalfPhoneViterbiSelector,
    JoinWeights,
    PredictedProsody,
    ProsodyPredictor,
    TargetWeights,
)
from neural_concat_tts.synthesizer import NeuralConcatSynthesizer, SynthesisOutput
from neural_concat_tts.types import (
    BreakLevel,
    HalfPhoneTarget,
    PhoneToken,
    Position,
    SelectedUnit,
    SelectionResult,
)
from neural_concat_tts.vc import knn_vc, load_speaker_pool

__all__ = [
    "BreakLevel",
    "DiphoneDatabase",
    "DiphoneDatabaseBuilder",
    "DiphoneSelector",
    "EnglishG2P",
    "FeatureStitcher",
    "HalfPhoneTarget",
    "HalfPhoneViterbiSelector",
    "JoinWeights",
    "NeuralConcatSynthesizer",
    "PhoneToken",
    "Position",
    "PredictedProsody",
    "ProsodyPredictor",
    "SelectedUnit",
    "SelectionResult",
    "SynthesisOutput",
    "TargetWeights",
    "TextFrontend",
    "UnitDatabase",
    "UnitDatabaseBuilder",
    "knn_vc",
    "load_speaker_pool",
]
