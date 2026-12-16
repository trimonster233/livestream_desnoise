"""Qwen3 transcription and forced alignment on the frozen segment clock."""

import os
import sys

from .audio_metrics import (EVAL_16K_SR, MODELS, SEED, char_errors, clip, eval_dir,
                            evaluation_inputs, normalize_text, parser, read_audio, read_rows, write_rows)


BATCH_SIZE = 8
ALIGN_QUANTUM_SEC = 0.08


def asr_record(segment, result, sense, raw):
    segment_id = segment['segment_id']
    text = result.text.strip()
    units = list(result.time_stamps) if result.time_stamps is not None else []
    assert units or not normalize_text(text), (segment_id, text, 'missing alignment')
    last = 0.0
    for unit in units:
        assert last <= unit.start_time <= unit.end_time <= segment['duration_sec'] + ALIGN_QUANTUM_SEC, (
            segment_id, segment['duration_sec'], last, unit)
        last = unit.end_time
    start = units[0].start_time if units else None
    end = units[-1].end_time if units else None
    reference = raw['qwen_asr_text'] if raw is not None else text
    cer, deletion, insertion = char_errors(reference, text)

    def delta(key, value):
        baseline = raw[key] if raw is not None else value
        if value is None or baseline is None:
            return None
        return round((value - baseline) * 1000, 3)

    return dict(segment_id=segment_id, qwen_asr_text=text, qwen_char_count=len(normalize_text(text)),
                sv_vs_qwen_cer=char_errors(text, sense['sv_clean_text'])[0], vs_raw_qwen_cer=cer,
                vs_raw_del_rate=deletion, vs_raw_ins_rate=insertion, align_word_count=len(units),
                align_speech_dur_sec=round(sum(unit.end_time - unit.start_time for unit in units), 3),
                align_start_sec=start, align_end_sec=end, align_delta_start_ms=delta('align_start_sec', start),
                align_delta_end_ms=delta('align_end_sec', end))


def load_model():
    sys.modules['kernels'] = None
    import torch
    from qwen_asr import Qwen3ASRModel

    assert torch.cuda.device_count() == 1, os.environ['CUDA_VISIBLE_DEVICES']
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    settings = dict(dtype=torch.bfloat16, device_map={'': 'cuda:0'}, local_files_only=True)
    model = Qwen3ASRModel.from_pretrained(str(MODELS / 'Qwen3-ASR-1.7B'), **settings,
                                         attn_implementation='sdpa', max_inference_batch_size=BATCH_SIZE,
                                         forced_aligner=str(MODELS / 'Qwen3-ForcedAligner-0.6B'),
                                         forced_aligner_kwargs=settings)
    assert model.model.device.type == model.forced_aligner.model.device.type == 'cuda'
    return model


def main():
    args = parser().parse_args()
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '5')
    os.environ.update(HF_HUB_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    segments, directory = evaluation_inputs(args)
    audio = read_audio(args.audio_id, args.model_id, segments)
    sense = read_rows(directory / 'nvasr.jsonl', segments)
    raw = ([None] * len(segments) if args.model_id == 'raw' else
           read_rows(eval_dir(args.audio_id, 'raw') / 'asr.jsonl', segments))
    model = load_model()
    rows = []
    for offset in range(0, len(segments), BATCH_SIZE):
        batch = segments[offset:offset+BATCH_SIZE]
        inputs = [(clip(audio, item), EVAL_16K_SR) for item in batch]
        try:
            results = model.transcribe(audio=inputs, language='Chinese', return_time_stamps=True)
            for index, (segment, result) in enumerate(zip(batch, results, strict=True), offset):
                rows.append(asr_record(segment, result, sense[index], raw[index]))
        except Exception as error:
            error.add_note(f"{directory}: {[item['segment_id'] for item in batch]}")
            raise
        print(f'Qwen3 ASR + alignment: {len(rows)}/{len(segments)}', flush=True)
    write_rows(directory / 'asr.jsonl', segments, rows)


if __name__ == '__main__':
    main()
