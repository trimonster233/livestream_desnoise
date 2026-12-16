# Denoise Agent Cross-Machine Engineering Contract

## 1. Objective & Downstream Scope
- Target scenario: Online livestreamer recordings (initial sample: `live` from `data/live.flv`, 48 kHz stereo, 949.51 s, Bilibili `娱乐·唱见`), extensible to any `--audio-id` / `--input-audio` for future multi-streamer samples.
- Downstream task: **Speech + Talking-Head / Character Motion / Lip-Sync Training**.
  - Must **strictly preserve all target human vocalizations** (speech, laughter, sighs, breathing, plosives/consonants, soft endings) with **exact temporal synchronization** (`|sync_lag_ms| <= 15 ms`, half a 30 fps frame).
  - Must **aggressively strip background music (BGM), instruments, sound effects, and non-vocal noise**.
  - Must emit **per-segment anomaly annotations** (`anomalies.jsonl`) so upstream data curation can filter unusable segments (pure BGM, BGM vocal bleed / multi-speaker overlap, residual BGM, dropped paralinguistics, sync drift, artifacts, singing segments).

## 2. Audio Input & Transfer Contract
- Only audio is transferred to `cigai77` (never `.flv`/video).
- Local extraction: `data/audio/<audio_id>_48k_stereo.flac` (`48000 Hz`, `2ch`, lossless FLAC).
- Remote canonical source: `/mnt/storage/ysl/project/denoise_agent/data/audio/<audio_id>_48k_stereo.wav` (`48000 Hz`, `2ch`, `PCM_16`, decoded once from FLAC on `cigai77`).
- Smoke-test clip: `data/audio/<audio_id>_smoke30s.wav` (30 s slice extracted from a BGM+speech active region of canonical WAV).

## 3. Candidate Denoising Models (2025+ & 2025+ Dataset Pipelines, All Ungated)
Unified CLI:
```bash
python -m src.denoise.run_denoise \
  --model <model_id> \
  --input <canonical_wav> \
  --output-dir <outputs/denoised/<audio_id>/<model_id>> \
  --gpu <gpu_id>
```
Models:
- `M0` `raw`: Pass-through reference (48 kHz stereo).
- `M1` `mel_roformer_big_beta6`: `pcunwa/Mel-Band-Roformer-big` (`big_beta6.ckpt` + `big_beta6.yaml`; fallback `big_beta5e` if unavailable), 2025 MVSEP vocal flagship, 44.1 kHz stereo, pure PyTorch.
- `M2` `bs_roformer_sw`: `jarredou/BS-ROFO-SW-Fixed` (6-stem Band-Split RoFormer, extract `vocals`), 2025, 44.1 kHz stereo, pure PyTorch.
- `M3` `bs_mamba2`: `EuiYeonKim/BSMamba2` / `openmirlab/bs-mamba2-infer` (arXiv:2508.14556, Aug 2025 sparse-region vocal separation); if `mamba_ssm` cannot run on `ZW-M890P` PPU without custom CUDA build, automatic documented fallback to `M3` `scnet_xl` (2025 MVSEP non-RoFormer pure-PyTorch vocal checkpoint).
- `M4` `mossformer2_se_48k`: `alibabasglab/MossFormer2_SE_48K` (ClearerVoice-Studio, 2025), native 48 kHz mono/stereo-handled, pure PyTorch.
- `M5` `zipenhancer_16k`: `iic/speech_zipenhancer_ans_multiloss_16k_base` (ICASSP 2025, ModelScope), 16 kHz mono, pure PyTorch.
- `M6` `anyenhance_v1`: `amphion/anyenhance` (IEEE TASLP 2025, Masked Generative voice/singing enhancer), 44.1 kHz, pure PyTorch (isolated `.venv-anyenhance`).
- `M7` `uvr_mdx_inst_hq3`: `UVR-MDX-NET-Inst_HQ_3` (2025 dataset pipeline anchor used in SoulX-Podcast 2025.10, NonVerbalSpeech-38K 2025.08, Emilia-NV 2025), 44.1 kHz stereo (`onnxruntime` CPU fallback on PPU).
- `M8` `flowsep`: `Audio-AGI/FlowSep` (2025 ungated text-queried Rectified Flow Matching replacement for gated `SAM-Audio`, prompt `"human speech and vocalization"` / `"speech"`); if weights/deps fail smoke on PPU, automatic documented fallback to `tfgridnet_urgent25` (`kohei0209/tfgridnet_urgent25`, Interspeech 2025 URGENT Track 1) or `mel_roformer_becruily` (`becruily/mel-band-roformer-vocals`, 2025).
- `M9` `cascade_top1_mossformer48k`: Two-stage cascade applying `M4` (`MossFormer2_SE_48K`) on top of the best Stage-1 music/vocal separator (`M1`/`M2`/`M3`).

Required outputs per model in `outputs/denoised/<audio_id>/<model_id>/`:
- `full.wav`: `48000 Hz`, mono or stereo PCM16 (length strictly within `±50 ms` of canonical input; no NaN/Inf; not all-zero). Also write `full_16k_mono.wav` (resampled via high-quality `soxr` / `torchaudio` once) for 16 kHz evaluators so every evaluator sees identical resampling.
- `run_meta.json`:
  ```json
  {
    "audio_id": "live",
    "model_id": "mel_roformer_big_beta6",
    "model_source": "pcunwa/Mel-Band-Roformer-big",
    "status": "ok",
    "fallback_used": null,
    "native_sr": 44100,
    "output_sr": 48000,
    "output_channels": 2,
    "input_duration_sec": 949.51,
    "output_duration_sec": 949.51,
    "duration_diff_ms": 0.0,
    "elapsed_sec": 42.1,
    "rtf": 0.0443,
    "peak_vram_gb": 4.2,
    "device": "cuda:0",
    "git_commit": "..."
  }
  ```

## 4. Zero-Drift Segmentation & Bucket Contract
Frozen once on `M0 (raw)` at `outputs/manifest/<audio_id>/segments.jsonl`. All denoised models are sliced strictly by these exact `[start_sec, end_sec]` timestamps (NO per-model re-VAD!).
Each line:
```json
{
  "segment_id": "live_0001",
  "audio_id": "live",
  "start_sec": 0.0,
  "end_sec": 12.4,
  "duration_sec": 12.4,
  "bucket": "B1_speech_bgm",
  "raw_rms_dbfs": -18.2,
  "raw_ced_music": 0.72,
  "raw_ced_instrument": 0.61,
  "raw_ced_singing": 0.08,
  "raw_ced_speech": 0.85,
  "raw_ced_laughter": 0.04,
  "raw_sensevoice_events": ["BGM"],
  "raw_nvasr_tags": [],
  "raw_asr_text": "..."
}
```
Buckets:
- `B1_speech_bgm`: Active speech + BGM (without primary singing, without detected NVV tags).
- `B2_paralinguistic_bgm`: Speech/vocalization containing paralinguistic events (`Multilingual-NVASR` tag or `SenseVoice` Laughter/Cry/Cough/Sneeze or `CED P(Laughter) >= 0.25`) + BGM.
- `B3_pure_bgm`: Pure BGM / non-speech pause (`raw_ced_music >= 0.35` and speech low / ASR empty or <= 2 chars).
- `B4_clean_speech`: Speech without significant BGM (`raw_ced_music < 0.15` and no `<|BGM|>`).
- `B5_singing_bgm`: Singing with accompaniment (`raw_ced_singing >= 0.35` or Omni `activity_type == "singing"`).

## 5. Multi-Pillar Evaluation & Anomaly Contract
All evaluators write `outputs/eval/<audio_id>/<model_id>/<evaluator>.jsonl`, 1 line per `segment_id`, asserting 100% ID coverage and zero NaN/Inf.
1. **Paralinguistic (`nvasr.jsonl`)**:
   - `Multilingual-NVASR` (`/mnt/storage/ysl/models/Multilingual-NVASR`, `.venv-nonverbal`): `nvasr_raw_text`, `nvasr_clean_text`, `nvasr_tags` (13 Chinese NVV tags), `nvasr_tag_counts`.
   - `SenseVoiceSmall` (`/mnt/storage/ysl/models/SenseVoiceSmall`, `.venv-nonverbal`): `sv_raw_text`, `sv_clean_text`, `sv_emotion`, `sv_events` (`BGM`, `Laughter`, `Applause`, `Cry`, `Cough`, `Sneeze`, `Speech`).
2. **ASR + Forced Alignment (`asr.jsonl`)**:
   - `Qwen3-ASR-1.7B` + `Qwen3-ForcedAligner-0.6B` (`/mnt/storage/ysl/models/Qwen3-ASR-1.7B`, `.venv-qwen3-asr`): `qwen_asr_text`, `qwen_char_count`, `sv_vs_qwen_cer`, `vs_raw_qwen_cer`, `vs_raw_del_rate`, `vs_raw_ins_rate`, `align_word_count`, `align_speech_dur_sec`, `align_start_sec`, `align_end_sec`, `align_delta_start_ms`, `align_delta_end_ms`.
3. **Audio Activity + Sync + Aesthetics (`activity.jsonl`)**:
   - `CED-base` (`mispeech/ced-base`, 4s window / 2s hop averaged + max over segment): `ced_music_mean`, `ced_music_max`, `ced_instrument_mean`, `ced_singing_mean`, `ced_speech_mean`, `ced_laughter_mean`.
   - `Audiobox-Aesthetics` (`facebook/audiobox-aesthetics`): `ab_pq`, `ab_pc`, `ab_ce`, `ab_cu`.
   - Signal & Lip-Sync Integrity vs Raw: `rms_dbfs`, `rms_drop_db_vs_raw`, `sync_lag_ms` (envelope cross-correlation lag in `[-200, +200] ms`), `sync_corr_peak`, `active_frame_truncation_rate`.
4. **Fine-Grained Semantic Audio Understanding (`omni.jsonl`)**:
   - `Qwen3-Omni-30B-A3B-Instruct` (`/mnt/storage/ysl/models/Qwen3-Omni-30B-A3B-Instruct` via SGLang port `8001`): strict JSON output per segment:
     ```json
     {
       "segment_id": "live_0001",
       "activity_type": "speech | singing | bgm_only | silence | speech_and_singing | multi_speaker",
       "has_bgm": false,
       "bgm_level": 0,
       "bgm_has_singer_vocal": false,
       "paralinguistic_heard": ["laughter"],
       "artifact_level": 0,
       "artifact_types": [],
       "usable_for_lipsync": true,
       "reason_zh": "..."
     }
     ```
5. **Anomaly Tagging (`anomalies.jsonl`)**:
   Each segment per model receives explicit boolean flags + `anomaly_tags: list[str]` + `keep_for_lipsync: bool`:
   - `pure_bgm_no_voice`
   - `singing_segment`
   - `bgm_vocal_bleed_or_multi_voice`
   - `bgm_residue_after_denoise`
   - `paralinguistic_dropped`
   - `asr_degraded_or_hallucinated`
   - `sync_drift_gt_15ms`
   - `severe_audio_artifact`

## 6. Download Policy & Red Lines
- **Download Source Policy (MANDATORY)**:
  1. Always check/download pretrained weights from **ModelScope** (`modelscope.cn` / `modelscope.snapshot_download`) FIRST.
  2. Only fall back to **HuggingFace** if the model is not available on ModelScope.
  3. **Size cap for HuggingFace downloads**: Before downloading any repo/file from HuggingFace, check its total download size (via `HfApi().repo_info(..., files_metadata=True)` or HTTP `HEAD`). If the required HF download exceeds **3.0 GB**, **DO NOT download it**—instead log it in `outputs/denoised/<audio_id>/skipped_models.jsonl` with `"reason": "hf_size_gt_3gb"` and switch to the designated `< 3 GB` / ModelScope fallback!
  4. **Gated models** (e.g., `facebook/sam-audio-base`, `facebook/sam-audio-large`): log into `outputs/denoised/<audio_id>/skipped_models.jsonl` with `"reason": "gated_access_required"` so they appear clearly in the final report's "Deferred / Pending Access" list.
- Never modify `/mnt/storage/ysl/models/`, `/mnt/storage/ysl/project/audiobook/`, `/mnt/storage/ysl/project/drama3/`, or existing `.venv-nonverbal` / `.venv-qwen3-asr`!
- All new files & caches live strictly under `/mnt/storage/ysl/project/denoise_agent/` (and standard HF/ModelScope hub caches).
- Zero silent `try-except` swallowing model failures: any failed model must record `"status": "failed"` with exact traceback in `run_meta.json`.
