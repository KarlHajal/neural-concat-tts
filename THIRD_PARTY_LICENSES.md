# Third-party licenses and attributions

`neural-concat-tts` (NC-TTS) is licensed under the MIT License (see [LICENSE](LICENSE)). It builds on the following open-source code, pretrained models, and speech datasets.

## Vendored code

- **WavLM architecture** (`src/neural_concat_tts/ssl/_wavlm_arch/`): Copyright (c) 2021 Microsoft (`microsoft/unilm`, adapted via `bshall/knn-vc`). Licensed under the MIT License.
- **HiFi-GAN architecture** (`src/neural_concat_tts/vocoder/_hifigan_arch/`): Copyright (c) 2020 Jungil Kong (`jik876/hifi-gan`, adapted via `bshall/knn-vc`). Licensed under the MIT License.

## Pretrained models

- **WavLM-Large** (not redistributed here; downloaded lazily only when enrolling raw speaker audio from `bshall/knn-vc` / `microsoft/unilm`): Code is MIT-licensed. Pretrained weights were released by Microsoft Research (`microsoft/unilm/tree/master/wavlm`) after pretraining on Libri-Light, GigaSpeech, and VoxPopuli; check the upstream UniLM/GigaSpeech terms for commercial use.
- **HiFi-GAN V1 (`prematch_g_02500000.pt`)** (downloaded automatically from `bshall/knn-vc`): MIT License; trained on LibriSpeech `train-clean-100` (CC-BY-4.0).
- **Vocos-Base v2 (`vocoders/vocos_base_v2_fp16.pt`)**: ConvNeXt + iSTFT vocoder architecture inspired by Charactr Vocos (MIT License), trained from scratch on LibriSpeech `train-clean-100` (CC-BY-4.0). Released under MIT with LibriSpeech CC-BY-4.0 attribution.

## Pre-indexed databases and demo audio

- **CMU Arctic (`slt_pq64`)**: Derived from `cmu_us_slt_arctic` in the CMU_ARCTIC Speech Databases. Copyright (c) 2003 Carnegie Mellon University (John Kominek and Alan W. Black, Language Technologies Institute, CMU). Released under the CMU_ARCTIC permissive BSD-style license.
- **LJSpeech (`lj_24h_pq64`, `lj_24h_pq128`)**: Derived from The LJ Speech Dataset v1.1 (Keith Ito and Linda Johnson, 2017). Public Domain.
- **Multi-speaker pools (`speakers/librispeech_*.npz`) and demo voice previews (`space/examples/*.flac`)**: Derived from speakers `1089`, `121`, and `1188` in LibriSpeech `test-clean` (Vassil Panayotov, Guoguo Chen, Daniel Povey, and Sanjeev Khudanpur, *LibriSpeech: an ASR corpus based on public domain audio books*, ICASSP 2015). Licensed under CC-BY-4.0.

## Optional dependencies (installed separately)

- `cmudict`: BSD-2-Clause
- `g2p-en`: Apache-2.0
- `faiss-cpu`: MIT
- Charsiu forced aligner (`charsiu/en_w2v2_fc_10ms`): Apache-2.0
