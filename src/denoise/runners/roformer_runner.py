"""Lane 1 CLI, sample-aligned overlap-add and MSST vocal inference."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import time
import traceback

import numpy as np
import soundfile as sf
import yaml

from src.denoise.contract import (
    CANONICAL_SR,
    get_git_commit,
    resample_audio,
    save_denoised_outputs,
    write_run_meta,
)

ROOT = Path(__file__).resolve().parents[3]
WEIGHTS = ROOT / "weights/lane1"
MSST = ROOT / "third_party/lane1/msst"
NATIVE_SR = 44100
SEED = 0
TORCH_THREADS = 4
MEL = "mel_roformer_big_beta6"
BS = "bs_roformer_sw"
SOURCES = {
    MEL: "pcunwa/Mel-Band-Roformer-big/big_beta6.ckpt (ModelScope: OhMyDearAI/audio-separator-models)",
    BS: "jarredou/BS-ROFO-SW-Fixed (SHA-256 mirror: lainlives/audio-separator-models/BS-Roformer-SW.ckpt)",
}
MS_MIRROR = "https://modelscope.cn/models/OhMyDearAI/audio-separator-models/resolve/master"
RELEASES = "https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/download"


def fetch_asset(filename, url, sha256):
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    path = WEIGHTS / filename
    source = path if path.exists() else path.with_suffix(path.suffix + ".download")
    if source != path:
        subprocess.run([
            "curl", "-fsSL", "--retry", "3", "--connect-timeout", "30",
            "--output", str(source), url,
        ], check=True)
    with source.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != sha256:
        raise ValueError(f"{source}: expected SHA-256 {sha256}, got {actual}")
    if source != path:
        source.replace(path)
    print(f"{path.name}: sha256={actual}", flush=True)


def overlap_add(mix, predict, chunk_size, step, hop, batch_size):
    """Predict [B,2,T] chunks on one STFT grid and crop the exact original interval."""
    assert mix.ndim == 2 and mix.shape[0] == 2 and mix.dtype == np.float32, (mix.shape, mix.dtype)
    assert batch_size > 0 and 0 < step < chunk_size and step % hop == 0, (batch_size, step, chunk_size, hop)
    length = mix.shape[1]
    margin = (chunk_size // 2 // hop) * hop
    assert 0 < margin < chunk_size - 1 and length > 0, (margin, length)
    tail = (chunk_size - length - 2 * margin) % step
    padded = np.pad(mix, ((0, 0), (margin, margin + tail)), mode="reflect")
    window = np.hanning(chunk_size).astype(np.float32)
    result = np.zeros_like(padded)
    weight = np.zeros(padded.shape[1], dtype=np.float32)
    starts = range(0, padded.shape[1] - chunk_size + 1, step)
    print(f"chunks={len(starts)} chunk_size={chunk_size} step={step} hop={hop} batch={batch_size}", flush=True)
    for index in range(0, len(starts), batch_size):
        offsets = starts[index:index + batch_size]
        batch = np.stack([padded[:, start:start + chunk_size] for start in offsets])
        vocals = predict(batch)
        assert vocals.shape == batch.shape and vocals.dtype == np.float32, (
            offsets, vocals.shape, vocals.dtype, batch.shape
        )
        assert np.isfinite(vocals).all(), f"non-finite vocal prediction at offsets {offsets}"
        for start, vocal in zip(offsets, vocals, strict=True):
            result[:, start:start + chunk_size] += vocal * window
            weight[start:start + chunk_size] += window
    interval = slice(margin, margin + length)
    assert np.all(weight[interval] > 0), f"uncovered samples: {length=}, {chunk_size=}, {step=}"
    return result[:, interval] / weight[interval]


def load_msst(name, model_class):
    import torch

    config_path = WEIGHTS / f"{name}.yaml"
    config = yaml.load(config_path.read_text(), Loader=yaml.FullLoader)
    audio = config["audio"]
    assert (audio["sample_rate"], audio["num_channels"]) == (NATIVE_SR, 2), (config_path, audio)
    assert not config["inference"].get("normalize", False), config_path
    model = model_class(**config["model"])
    checkpoint = WEIGHTS / f"{name}.ckpt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    print(f"checkpoint={checkpoint} config={config_path}", flush=True)
    return model.eval().to("cuda:0"), config


def separate_msst(mix, model, config, *, bs_roformer=False):
    import torch

    training, inference, params = config["training"], config["inference"], config["model"]
    target = training["target_instrument"]
    stems = [target] if target else training["instruments"]
    assert stems.count("vocals") == 1 and len(stems) == params.get("num_stems", len(stems)), stems
    assert params.get("sources", stems) == stems, (params.get("sources"), stems)
    vocal_index = stems.index("vocals")
    if bs_roformer:
        assert len(stems) == 6, stems
    chunk = inference.get("chunk_size", config["audio"]["chunk_size"])
    hop = params.get("stft_hop_length") or params["hop_size"]
    step = chunk // inference["num_overlap"] // hop * hop

    def predict(batch):
        tensor = torch.from_numpy(batch).to("cuda:0")
        if bs_roformer:
            output = model(tensor, active_stem_ids=[vocal_index])
        else:
            output = model(tensor)
        if output.ndim == 4:
            assert output.shape[1] == (1 if bs_roformer else len(stems)), (output.shape, stems)
            output = output[:, 0 if bs_roformer else vocal_index]
        else:
            assert len(stems) == 1 and output.ndim == 3, (output.shape, stems)
        return output.float().cpu().numpy()

    with torch.inference_mode(), torch.autocast("cuda", enabled=training["use_amp"]):
        return overlap_add(mix, predict, chunk, step, hop, inference["batch_size"])


def separate(mix, meta):
    from models.bs_roformer import BSRoformer, MelBandRoformer

    if meta["model_id"] == BS:
        return separate_msst(mix, *load_msst("BS-Roformer-SW", BSRoformer), bs_roformer=True)
    try:
        loaded = load_msst("big_beta6", MelBandRoformer)
    except (OSError, RuntimeError, ValueError, EOFError, pickle.UnpicklingError, yaml.YAMLError) as error:
        traceback.print_exc()
        meta["fallback_used"] = f"big_beta5e (reason: {type(error).__name__}: {error})"
        meta["model_source"] = SOURCES[MEL].replace("big_beta6", "big_beta5e")
        fetch_asset("big_beta5e.yaml", f"{MS_MIRROR}/roformers/config_melband_roformer_big_beta5e.yaml",
                    "cc615390b1a38b80a0115f26c0fc29140cb59ab255fbda1380d9f466bd7d4201")
        fetch_asset("big_beta5e.ckpt", f"{MS_MIRROR}/roformers/melband_roformer_big_beta5e.ckpt",
                    "32b876e1163716a9a007438b5a5107069586aa9b9ca653a5f63013b1edf6920c")
        loaded = load_msst("big_beta5e", MelBandRoformer)
    return separate_msst(mix, *loaded)


def run_cli(sources, separator, *, cpu=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=sources)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--gpu", required=True, type=int, choices=(0, 1))
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    cache = ROOT / ".venv-sep/cache"
    os.environ["XDG_CACHE_HOME"] = str(cache)
    os.environ["NUMBA_CACHE_DIR"] = str(cache / "numba")
    os.environ["TMPDIR"] = str(ROOT / ".venv-sep/tmp")
    sys.path.insert(0, str(MSST))
    meta = dict(
        audio_id=args.input.stem.removesuffix("_48k_stereo"), model_id=args.model,
        model_source=sources[args.model], status="failed", fallback_used=None,
        native_sr=NATIVE_SR, device="cpu" if cpu else f"cuda:{args.gpu}",
        git_commit=get_git_commit(ROOT), peak_vram_gb=0.0,
    )
    start = time.perf_counter()
    try:
        import torch

        torch.set_num_threads(TORCH_THREADS)
        if not cpu:
            torch.cuda.init()
            assert torch.cuda.device_count() == 1, f"expected GPU {args.gpu} only"
            torch.cuda.reset_peak_memory_stats(0)
            torch.manual_seed(SEED)
        print(f"input={args.input} output={args.output_dir} device={meta['device']} seed={SEED}", flush=True)
        info = sf.info(args.input)
        assert (info.samplerate, info.channels, info.subtype) == (CANONICAL_SR, 2, "PCM_16"), info
        wav, rate = sf.read(args.input, dtype="float32", always_2d=True)
        assert wav.shape == (info.frames, 2) and np.isfinite(wav).all(), (args.input, wav.shape)
        duration = info.frames / rate
        meta["input_duration_sec"] = round(duration, 6)
        mix = resample_audio(wav, rate, NATIVE_SR).T.copy()
        del wav
        vocals = separator(mix, meta)
        assert vocals.shape == mix.shape and vocals.dtype == np.float32, (args.input, vocals.shape, mix.shape)
        assert np.isfinite(vocals).all(), f"non-finite vocals for {args.input}"
        if not cpu:
            torch.cuda.synchronize(0)
            meta["peak_vram_gb"] = round(torch.cuda.max_memory_allocated(0) / 1024**3, 4)
        stats = save_denoised_outputs(vocals.T, NATIVE_SR, args.output_dir, duration)
        for key in ("output_sr", "output_channels", "output_duration_sec", "duration_diff_ms", "rms_dbfs", "peak_abs"):
            meta[key] = stats[key]
        meta["status"] = "ok"
    except Exception:
        meta["traceback"] = traceback.format_exc()
        raise
    finally:
        elapsed = time.perf_counter() - start
        meta["elapsed_sec"] = round(elapsed, 6)
        meta["rtf"] = round(elapsed / meta["input_duration_sec"], 6) if meta.get("input_duration_sec") else None
        write_run_meta(args.output_dir, meta)
        print(json.dumps(meta, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    run_cli(SOURCES, separate)
