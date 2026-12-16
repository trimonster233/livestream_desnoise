"""Join by the frozen ID order, never by inferred speech boundaries."""

from .audio_metrics import BUCKETS, eval_dir, load_segments, parser, read_rows, write_rows
from .eval_omni import validate_omni
from .profile_and_slice import LAUGHTER_HIGH, MUSIC_HIGH, PARA_EVENTS


PILLARS = ('nvasr', 'asr', 'activity', 'omni')
FLAGS = ('pure_bgm_no_voice', 'singing_segment', 'bgm_vocal_bleed_or_multi_voice',
         'bgm_residue_after_denoise', 'paralinguistic_dropped', 'asr_degraded_or_hallucinated',
         'sync_drift_gt_15ms', 'severe_audio_artifact')
DRIFT_LIMIT_MS = 15
ASR_CER_LIMIT = 0.30
CLEAN_CER_LIMIT = 0.20
DELETION_LIMIT = 0.30
AGREEMENT_MARGIN = 0.10
DUAL_CER_LIMIT = 0.35
SHORT_RAW_CHARS = 2
MIN_DELETION_CHARS = 5
SEVERE_ARTIFACT_LEVEL = 2


def load_pillars(directory, segments):
    columns = [read_rows(directory / f'{name}.jsonl', segments) for name in PILLARS]
    for segment, row in zip(segments, columns[-1], strict=True):
        validate_omni(row, segment['segment_id'])
    return [dict(zip(PILLARS, values, strict=True)) for values in zip(*columns, strict=True)]


def vocal_events(record):
    nv = record['nvasr']
    labels = set(nv['nvasr_tags']) | PARA_EVENTS.intersection(nv['sv_events'])
    labels.update(record['omni']['paralinguistic_heard'])
    if record['activity']['ced_laughter_mean'] >= LAUGHTER_HIGH:
        labels.add('Laughter')
    aliases = {'breathing': 'breath', 'laugh': 'laughter', 'crying': 'cry'}
    return {aliases.get(label.casefold(), label.casefold()) for label in labels}


def asr_degraded(bucket, raw, current):
    raw_chars, cur_chars = raw['qwen_char_count'], current['qwen_char_count']
    cur_cer, cur_del = current['vs_raw_qwen_cer'], current['vs_raw_del_rate']
    raw_agree, cur_agree = raw['sv_vs_qwen_cer'], current['sv_vs_qwen_cer']
    return (
        ((bucket == BUCKETS[2] or raw_chars <= SHORT_RAW_CHARS) and cur_chars > SHORT_RAW_CHARS)
        or (bucket == BUCKETS[3] and cur_cer > CLEAN_CER_LIMIT)
        or (raw_chars >= MIN_DELETION_CHARS and cur_del > DELETION_LIMIT)
        or (cur_cer > ASR_CER_LIMIT and
            (cur_agree > raw_agree + AGREEMENT_MARGIN or cur_agree > DUAL_CER_LIMIT))
    )


def anomaly_record(segment, raw, current, is_raw):
    omni, activity = current['omni'], current['activity']
    kind = omni['activity_type']
    music = (omni['has_bgm'] or 'BGM' in current['nvasr']['sv_events'] or
             activity['ced_music_mean'] >= MUSIC_HIGH)
    flags = dict(
        pure_bgm_no_voice=segment['bucket'] == BUCKETS[2] or kind in ('bgm_only', 'silence'),
        singing_segment=segment['bucket'] == BUCKETS[4] or kind in ('singing', 'speech_and_singing'),
        bgm_vocal_bleed_or_multi_voice=omni['bgm_has_singer_vocal'] or kind == 'multi_speaker',
        bgm_residue_after_denoise=not is_raw and music,
        paralinguistic_dropped=not is_raw and bool(vocal_events(raw) - vocal_events(current)),
        asr_degraded_or_hallucinated=not is_raw and asr_degraded(segment['bucket'], raw['asr'], current['asr']),
        sync_drift_gt_15ms=abs(activity['sync_lag_ms']) > DRIFT_LIMIT_MS,
        severe_audio_artifact=omni['artifact_level'] >= SEVERE_ARTIFACT_LEVEL,
    )
    assert tuple(flags) == FLAGS and all(type(value) is bool for value in flags.values()), segment
    tags = [name for name, value in flags.items() if value]
    return dict(segment_id=segment['segment_id'], **flags, anomaly_tags=tags,
                keep_for_lipsync=not tags and omni['usable_for_lipsync'])


def main():
    args = parser().parse_args()
    segments = load_segments(args.audio_id)
    directory = eval_dir(args.audio_id, args.model_id)
    current = load_pillars(directory, segments)
    is_raw = args.model_id == 'raw'
    raw = current if is_raw else load_pillars(eval_dir(args.audio_id, 'raw'), segments)
    rows = [anomaly_record(segment, baseline, candidate, is_raw)
            for segment, baseline, candidate in zip(segments, raw, current, strict=True)]
    write_rows(directory / 'anomalies.jsonl', segments, rows)


if __name__ == '__main__':
    main()
