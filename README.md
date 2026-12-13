# NC-TTS (`neural-concat-tts`)

Concatenative text-to-speech in WavLM-Large layer 6 space, paired with kNN-VC and HiFi-GAN or Vocos vocoding. No acoustic model training required.

![NC-TTS pipeline](assets/nc_tts_pipeline.gif)

## Configurations

Hosted on HuggingFace at [`karlhajal/neural-concat-tts`](https://huggingface.co/karlhajal/neural-concat-tts). Databases are compressed with FAISS `OPQ + PQ` and decoded in NumPy.

| Preset | Voice DB + Vocoder | Size | CPU speed | UTMOS | WER (%) |
|---|---|---:|---:|---:|---:|
| **Best quality** | `lj_24h_pq64` (24 h) + `HiFi-GAN V1` | **333 MB** | — | **4.14** | **2.90–3.34*** |
| **Compact** | `slt_pq64` (56 min) + `Vocos-Base v2` | **45 MB** | **9–11x RT†** | 3.75† | 3.82† |

Evaluated on Flores+ (`240` utterances; UTMOS, Whisper-Large-v3 WER). \*`2.90%` with 45 KB prosody predictor (`lj_24h`), `3.34%` without (`lj_24h_pq128`). †Measured on `slt_pq128` + `Vocos-Base v2`.

Multi-speaker kNN-VC works best with several minutes of target speech. Three LibriSpeech speaker pools (`16 MB` each) are hosted on Hub (`4.14 UTMOS`, `4.65% WER`, `0.728 SECS` on 20 unseen LibriSpeech speakers).

## Quick start

Requires Python 3.10-3.12 and `uv`.

```bash
uv sync --extra g2p
```

```python
from neural_concat_tts import NeuralConcatSynthesizer
from neural_concat_tts.hub import download_speaker_from_hub

# Best quality (333 MB)
synth = NeuralConcatSynthesizer.from_pretrained(voice="lj_24h_pq64", vocoder="hifigan-v1")
audio = synth.synthesize("The quick brown fox jumps over the lazy dog.")

# Multi-speaker conversion
target_pool = download_speaker_from_hub("librispeech_1089_male")
audio_male = synth.synthesize("Hello in a different voice.", target_speaker_feats=target_pool)

# Compact (45 MB, ~10x RT on CPU)
edge = NeuralConcatSynthesizer.from_pretrained(voice="slt_pq64", vocoder="vocos-base-v2")
audio_edge = edge.synthesize("One hour of speech fits in sixteen megabytes.")
```

CLI and Gradio demo:

```bash
uv run neural-concat-tts synth --db databases/slt_pq64 --text "Hello from NC-TTS." --output out.wav

uv sync --extra g2p --extra space
uv run python space/app.py
```

## Pipeline

1. **Frontend** (`neural_concat_tts.frontend`): English text normalization, CMUdict + NumPy `g2p_en` GRU fallback, half-phone targets.
2. **Unit selection** (`neural_concat_tts.selection`): Beam-pruned Viterbi search in WavLM-Large layer 6 space with zero-cost contiguous spans and ±1-frame splicing.
3. **kNN-VC** (`neural_concat_tts.vc`): `k=4` cosine nearest-neighbor retrieval against the database speaker or a target speaker pool.
4. **Vocoder** (`neural_concat_tts.vocoder`): HiFi-GAN V1 or Vocos-Base v2 (`16 kHz`).

## Compress a custom database

```bash
uv sync --extra fast-knn
uv run neural-concat-tts quantize --db databases/my_voice --output databases/my_voice_pq64 --pq 64
```

## Development

```bash
uv sync --extra g2p --extra dev
uv run ruff check src tests scripts space
uv run pytest
```

## License

MIT. See [LICENSE](LICENSE) and [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
