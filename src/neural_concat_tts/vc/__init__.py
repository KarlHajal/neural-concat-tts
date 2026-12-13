"""Zero-shot voice conversion modules."""

from neural_concat_tts.vc.knn import (
    ViterbiVCResult,
    knn_vc,
    load_speaker_pool,
    viterbi_knn_vc,
)

__all__ = ["ViterbiVCResult", "knn_vc", "load_speaker_pool", "viterbi_knn_vc"]
