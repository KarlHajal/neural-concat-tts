---
license: mit
language:
- en
tags:
- text-to-speech
- tts
- voice-conversion
- knn-vc
- wavlm
- concatenative-synthesis
- vocos
- hifigan
pipeline_tag: text-to-speech
---

# NC-TTS

Unit inventories, LibriSpeech speaker pools, and Vocos weights for **[NC-TTS](https://github.com/KarlHajal/neural-concat-tts)**.

![NC-TTS pipeline](nc_tts_pipeline.gif)

## Configurations

| Preset | Voice DB + Vocoder | Size | CPU speed | UTMOS | WER (%) |
|---|---|---:|---:|---:|---:|
| **Best quality** | `lj_24h_pq64/` (24 h) + `HiFi-GAN V1` | **333 MB** | — | **4.14** | **2.90–3.34*** |
| **Compact** | `slt_pq64/` (56 min) + `vocoders/vocos_base_v2_fp16.pt` | **45 MB** | **9–11x RT†** | 3.75† | 3.82† |

\*`2.90%` with prosody predictor (`lj_24h`), `3.34%` without (`lj_24h_pq128`). †Measured on `slt_pq128` + `Vocos-Base v2`. Also includes `lj_24h_pq128/` (`563 MB`) and three LibriSpeech speaker pools under `speakers/` (`16 MB` each). HiFi-GAN V1 downloads from `bshall/knn-vc` when `vocoder="hifigan-v1"`.

## Usage

```python
from neural_concat_tts import NeuralConcatSynthesizer
from neural_concat_tts.hub import download_speaker_from_hub

synth = NeuralConcatSynthesizer.from_pretrained(voice="lj_24h_pq64", vocoder="hifigan-v1")
audio = synth.synthesize("The quick brown fox jumps over the lazy dog.")

pool = download_speaker_from_hub("librispeech_1089_male")
audio_male = synth.synthesize("Hello in a different voice.", target_speaker_feats=pool)
```

## Licenses

MIT code and Vocos weights. Derived from CMU_ARCTIC, LJSpeech 1.1, and LibriSpeech (CC-BY-4.0). See [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
