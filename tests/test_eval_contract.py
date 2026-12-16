from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.eval.aggregate_report import MEANS, SPEECH_BUCKETS, listening_pack, representatives, summarize
from src.eval.anomalies import FLAGS, SEVERE_ARTIFACT_LEVEL, anomaly_record, load_pillars
from src.eval.audio_metrics import (BUCKETS, CANONICAL_SR, EVAL_16K_SR, OUTPUTS, ROOT, bounds,
                                    char_errors, eval_dir, load_segments, read_rows, rms_dbfs,
                                    sync_metrics, validate_rows, wav_path)
from src.eval.eval_asr import asr_record
from src.eval.eval_nvasr import NV_TAGS, parse_text
from src.eval.eval_omni import DEFAULT_URL, evaluate, listen, validate_omni
from src.eval.profile_and_slice import bucket_for, enrich, split_timeline
from src.eval.run_all_eval import STAGES, digest, run_stages, verify_evaluation


def test_rms_and_activity_mask():
    zeros = np.zeros(EVAL_16K_SR, dtype=np.float32)
    loud = zeros + 0.5
    assert rms_dbfs(loud) == pytest.approx(-6.0206, abs=1e-4)
    assert np.isfinite(rms_dbfs(zeros))
    assert sync_metrics(zeros, zeros) == dict(sync_lag_ms=0, sync_corr_peak=0, active_frame_truncation_rate=0)
    metrics = sync_metrics(np.concatenate((zeros, loud, loud)), np.concatenate((zeros, loud, zeros)))
    assert metrics['active_frame_truncation_rate'] == 0.5
    with pytest.raises(AssertionError):
        sync_metrics(loud, zeros[:-1])
    with pytest.raises(AssertionError):
        rms_dbfs(np.array([np.inf]))


@pytest.mark.parametrize('delay', [25, -10, 0, -200, 200])
def test_signed_envelope_lag(delay):
    random = np.random.default_rng(0)
    signal = random.normal(size=EVAL_16K_SR * 5).astype(np.float32)
    signal[:EVAL_16K_SR] = signal[-EVAL_16K_SR:] = 0
    shifted = np.roll(signal, delay * EVAL_16K_SR // 1000) * 0.5
    values = sync_metrics(signal, shifted)
    assert values['sync_lag_ms'] == delay
    assert 0.90 < values['sync_corr_peak'] <= 1


@pytest.mark.parametrize(('reference', 'hypothesis', 'scores'), [
    ('你好，世界！', '你好世界', (0, 0, 0)), ('ＡBC 二', 'abc二', (0, 0, 0)),
    ('甲乙丙丁', '甲乙丁', (0.25, 0.25, 0)), ('春夏秋冬', '春夏夏秋冬', (0.25, 0, 0.25)),
    ('你好', '您好', (0.5, 0, 0)), ('', '', (0, 0, 0)), ('', '幻觉', (2, 0, 2)),
])
def test_chinese_cer(reference, hypothesis, scores):
    assert char_errors(reference, hypothesis) == scores


def test_asr_reference_and_no_alignment():
    segment = dict(segment_id='test_1', duration_sec=10)
    raw = dict(qwen_asr_text='好呀', align_start_sec=1.0, align_end_sec=1.8)
    result = SimpleNamespace(text='好', time_stamps=[SimpleNamespace(start_time=1.08, end_time=1.68)])
    row = asr_record(segment, result, {'sv_clean_text': '好'}, raw)
    assert (row['align_delta_start_ms'], row['align_delta_end_ms']) == (80, -120)
    assert row['vs_raw_del_rate'] == 0.5
    empty = asr_record(segment, SimpleNamespace(text='', time_stamps=None), {'sv_clean_text': ''}, raw)
    assert empty['align_start_sec'] is None and empty['align_delta_start_ms'] is None
    assert empty['vs_raw_del_rate'] == 1 and empty['align_word_count'] == 0


def test_tag_parsing():
    text = '<|zh|>[Sigh]嗯[Breathing][Sigh][Crying]'
    row = parse_text('test_1', text, '<|zh|><|HAPPY|><|BGM|><|Laughter|><|woitn|>你好')
    assert row['nvasr_tag_counts'] == {'Breathing': 1, 'Sigh': 2}
    assert row['nvasr_extra_tags'] == ['Crying'] and row['nvasr_clean_text'] == '嗯'
    assert row['sv_events'] == ['BGM', 'Laughter'] and row['sv_emotion'] == 'HAPPY'
    assert len(NV_TAGS) == 13 and row['sv_clean_text'] == '你好'


def example():
    return dict(nvasr=dict(nvasr_tags=[], sv_events=[]),
                asr=dict(qwen_char_count=4, vs_raw_qwen_cer=0., vs_raw_del_rate=0., sv_vs_qwen_cer=0.),
                activity=dict(ced_music_mean=0.05, ced_speech_mean=0.8, ced_laughter_mean=0.,
                              ced_singing_mean=0., sync_lag_ms=0),
                omni=dict(segment_id='test_1', activity_type='speech', has_bgm=False, bgm_level=0,
                          bgm_has_singer_vocal=False, paralinguistic_heard=[], artifact_level=0,
                          artifact_types=[], usable_for_lipsync=True, reason_zh='清晰的单人说话。'))


def test_all_buckets_and_contiguous_silence():
    data = example()
    assert bucket_for(*data.values()) == BUCKETS[3]
    data['activity']['ced_music_mean'] = 0.5
    assert bucket_for(*data.values()) == BUCKETS[0]
    data['nvasr']['nvasr_tags'] = ['Breathing']
    assert bucket_for(*data.values()) == BUCKETS[1]
    data['omni']['activity_type'] = 'singing'
    assert bucket_for(*data.values()) == BUCKETS[4]
    data['omni']['activity_type'] = 'bgm_only'
    assert bucket_for(*data.values()) == BUCKETS[2]
    signal = np.zeros((31 * CANONICAL_SR + 11, 2), np.float32)
    timeline = split_timeline(signal, 'test')
    assert sum(round(row['duration_sec'] * CANONICAL_SR) for row in timeline) == len(signal)


def test_anomaly_flags_and_keep():
    segment = dict(segment_id='test_1', bucket=BUCKETS[0])
    raw = example()
    assert anomaly_record(segment, raw, raw, True)['keep_for_lipsync']
    raw['nvasr']['nvasr_tags'] = ['Laughter']
    current = deepcopy(raw)
    current['activity']['sync_lag_ms'] = -15
    assert not anomaly_record(segment, raw, current, False)['anomaly_tags']
    current['nvasr']['nvasr_tags'] = []
    current['omni'].update(has_bgm=True, bgm_has_singer_vocal=True, artifact_level=3, activity_type='singing')
    current['activity']['sync_lag_ms'] = -16
    current['asr'].update(vs_raw_qwen_cer=0.6, sv_vs_qwen_cer=0.4)
    record = anomaly_record(segment, raw, current, False)
    assert record['anomaly_tags'] == list(FLAGS[1:]) and not record['keep_for_lipsync']
    current['omni'].update(activity_type='bgm_only', paralinguistic_heard=['laughter'])
    record = anomaly_record(segment, raw, current, False)
    assert record['pure_bgm_no_voice'] and not record['paralinguistic_dropped']
    assert not anomaly_record(segment, current, current, True)['bgm_residue_after_denoise']


@pytest.mark.parametrize('level', range(4))
def test_artifact_threshold(level):
    assert SEVERE_ARTIFACT_LEVEL == 2
    segment = dict(segment_id='test_1', bucket=BUCKETS[0])
    raw = example()
    current = deepcopy(raw)
    current['omni']['artifact_level'] = level
    for is_raw in (False, True):
        row = anomaly_record(segment, raw, current, is_raw)
        assert row['severe_audio_artifact'] == (level >= 2)
        assert row['keep_for_lipsync'] == (level < 2)


@pytest.mark.parametrize('bucket,raw_chars,chars,cer,deletion,raw_agree,agree,flag', [
    (BUCKETS[0], 10, 16, .80, .10, .65, .12, False),  # recovered speech
    (BUCKETS[1], 10, 12, .70, .30, .25, .35, False),  # exact limits
    (BUCKETS[1], 5, 3, .40, .40, .65, .10, True),     # swallowed words
    (BUCKETS[0], 4, 2, .50, .50, .65, .10, False),
    (BUCKETS[2], 6, 3, .10, .00, .10, .10, True),
    (BUCKETS[0], 2, 3, .50, .00, .10, .10, True),
    (BUCKETS[2], 2, 2, .00, .00, .10, .10, False),
    (BUCKETS[3], 10, 10, .20, .00, .20, .20, False),
    (BUCKETS[3], 10, 10, .21, .00, .20, .20, True),
    (BUCKETS[0], 10, 10, .30, .00, .10, .50, False),
    (BUCKETS[0], 10, 10, .31, .00, .10, .21, True),
    (BUCKETS[0], 10, 10, .31, .00, .60, .36, True),
])
def test_asr_degradation(bucket, raw_chars, chars, cer, deletion, raw_agree, agree, flag):
    segment = dict(segment_id='test_1', bucket=bucket)
    raw, current = example(), example()
    raw['asr'].update(qwen_char_count=raw_chars, sv_vs_qwen_cer=raw_agree)
    current['asr'].update(qwen_char_count=chars, vs_raw_qwen_cer=cer, vs_raw_del_rate=deletion,
                          sv_vs_qwen_cer=agree)
    assert anomaly_record(segment, raw, current, False)['asr_degraded_or_hallucinated'] is flag
    assert not anomaly_record(segment, raw, current, True)['asr_degraded_or_hallucinated']


def test_summary_paired_retention_and_empty_bucket():
    assert SPEECH_BUCKETS == (BUCKETS[0], BUCKETS[1], BUCKETS[3])
    raw = {key: example() for key in ('one', 'two', 'three')}
    raw['one']['nvasr']['nvasr_tags'] = ['Laughter', 'Sigh', 'Sigh']
    raw['two']['omni']['paralinguistic_heard'] = ['breath']
    rows = []
    for level, key in enumerate(reversed(raw)):
        row = example()
        for pillar, metrics in MEANS.items():
            row[pillar].update(dict.fromkeys(metrics, 0.0))
        row['asr'].update(align_delta_start_ms=None, align_delta_end_ms=None)
        row['nvasr']['nvasr_extra_tags'] = []
        row['omni'].update(bgm_level=level, has_bgm=level > 0)
        row['segment'] = dict(segment_id=key, bucket=BUCKETS[1], duration_sec=10)
        row['anomalies'] = dict.fromkeys((*FLAGS, 'keep_for_lipsync'), False)
        rows.append(row)
    rows[0]['nvasr']['nvasr_tags'] = ['Cough']  # no Raw events, excluded
    rows[1]['nvasr']['nvasr_tags'] = ['Breathing']
    rows[2]['nvasr']['sv_events'] = ['Laughter']
    run = dict(rtf=0.1, peak_vram_gb=2, native_sr=44100, output_channels=2, fallback_used=None)
    result = summarize('candidate', BUCKETS[1], rows, raw, run)
    assert result['nvv_raw_segments'] == 2 and result['nvv_retention_rate_vs_raw'] == .75
    assert result['nvasr_tag_raw_segments'] == 1 and result['nvasr_tag_retention_rate_vs_raw'] == 0
    assert result['omni_bgm_zero_rate'] == 1/3
    assert result['omni_bgm_low_rate'] == result['omni_has_bgm_rate'] == 2/3
    assert result['mean_abs_align_delta_start_ms'] is None
    empty = summarize('candidate', BUCKETS[2], [], raw, run)
    assert empty['segments'] == empty['keep_for_lipsync'] == 0
    assert all(empty[key] is None for key in ('nvv_retention_rate_vs_raw', 'nvasr_tag_retention_rate_vs_raw',
                                              'omni_bgm_zero_rate', 'omni_bgm_low_rate'))
    assert all(empty[key] == result[key] == value for key, value in run.items())


@pytest.mark.parametrize('change', [dict(has_bgm=1), dict(artifact_level=True), dict(bgm_level=4),
                                    dict(artifact_types=[2]), dict(activity_type='invalid'),
                                    dict(segment_id='other'), dict(extra=False), dict(reason_zh='')])
def test_omni_strict_json(change):
    with pytest.raises(ValueError):
        validate_omni(example()['omni'] | change, 'test_1')


def test_audio_payload_and_deterministic_retry():
    calls = []
    def handler(request):
        body = json.loads(request.content)
        calls.append(body)
        content = body['messages'][1]['content'][0]
        assert content['type'] == 'audio_url' and content['audio_url']['url'].startswith('data:audio/wav;base64,UklG')
        text = json.dumps(example()['omni']) if len(calls) == 2 else 'not json'
        return httpx.Response(200, json={'choices': [{'message': {'content': text}}]})
    with httpx.Client(transport=httpx.MockTransport(handler), trust_env=False) as client:
        row, attempt = listen(client, DEFAULT_URL, 'model', 'test_1', np.zeros(16000, np.float32))
    assert attempt == 2 and row == example()['omni']
    assert all(body['temperature'] == 0 and body['seed'] == 0 for body in calls)


def test_coverage_and_nonfinite_rejected():
    segments = [dict(segment_id='one'), dict(segment_id='two')]
    for bad in (segments[:1], segments[::-1], segments[:1] * 2):
        with pytest.raises(AssertionError):
            validate_rows(segments, bad, 'fixture')
    with pytest.raises(ValueError, match='one'):
        validate_rows(segments, [dict(segments[0], nested=[float('nan')]), segments[1]], 'fixture')


def test_omni_partial_parse_is_fatal(monkeypatch, tmp_path):
    def handler(request):
        if request.url.path == '/capacity':
            return httpx.Response(200, json={'total': 1, 'instances': [{'gpu': 6, 'limit': 1}]})
        if request.url.path == '/v1/models':
            return httpx.Response(200, json={'data': [{'id': 'mock'}]})
        return httpx.Response(200, json={'choices': [{'message': {'content': json.dumps(example()['omni'])}}]})
    client = httpx.Client
    monkeypatch.setattr(httpx, 'Client', lambda **kwargs: client(transport=httpx.MockTransport(handler), **kwargs))
    audio = np.zeros(EVAL_16K_SR, np.float32)
    with pytest.raises(ExceptionGroup, match='test_2'):
        evaluate(DEFAULT_URL, [('test_2', audio), ('test_1', audio)], tmp_path)
    stats = json.loads((tmp_path / 'omni_parse.json').read_text())
    assert stats['failed_ids'] == ['test_2'] and stats['parse_rate'] == 0.5
    assert not (tmp_path / 'omni.jsonl').exists()


@pytest.mark.parametrize('omni_first', [False, True])
def test_split_stages_preserve_hashes_and_gpu_assignment(monkeypatch, tmp_path, omni_first):
    for module in ('audio_metrics', 'run_all_eval'):
        monkeypatch.setattr(f'src.eval.{module}.OUTPUTS', tmp_path)
    directory = eval_dir('test', 'candidate')
    segments = [dict(segment_id='test_1')]
    manifest = tmp_path / 'manifest/test/segments.jsonl'
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps(segments[0]) + '\n')
    audio = wav_path('test', 'candidate')
    audio.parent.mkdir(parents=True)
    audio.write_bytes(b'fixture')
    (audio.parent / 'run_meta.json').write_text(json.dumps(dict(status='ok', audio_id='test', model_id='candidate')))
    seen = {}

    def stage(command, *, env, **kwargs):
        name = command[command.index('-m') + 1].split('.')[-1].removeprefix('eval_')
        seen[name] = env['CUDA_VISIBLE_DEVICES']
        row = example()['omni'] if name == 'omni' else segments[0]
        if name == 'omni':
            (directory / 'omni_parse.json').write_text(json.dumps(dict(segments=1, parsed=1, parse_rate=1.0)))
        (directory / f'{name}.jsonl').write_text(json.dumps(row) + '\n')
        return SimpleNamespace(returncode=0, stderr='')

    monkeypatch.setattr('src.eval.run_all_eval.subprocess', SimpleNamespace(run=stage, PIPE=subprocess.PIPE))
    args = ('test', 'candidate', DEFAULT_URL, segments)
    gpus = dict(nvasr='0', asr='1', activity='0')
    for omni in (omni_first, not omni_first):
        run_stages(*args, gpus=gpus, only_omni=omni, skip_omni=not omni)
        assert json.loads((directory / 'run_meta.json').read_text())['status'] == 'partial'
    target = directory / 'asr.jsonl'
    original = target.read_bytes()
    target.write_bytes(original + b' ')
    with pytest.raises(AssertionError, match='asr.jsonl'):
        run_stages(*args, only_anomalies=True)
    assert 'anomalies' not in seen
    target.write_bytes(original)
    run_stages(*args, only_anomalies=True)
    verify_evaluation('test', 'candidate', segments)
    meta = json.loads((directory / 'run_meta.json').read_text())
    assert meta['gpu'] == seen == dict(gpus, omni='', anomalies='')
    assert set(meta['commands']) == set(meta['output_sha256']) == set(STAGES)


def test_paired_listening_pack(monkeypatch, tmp_path):
    monkeypatch.setattr('src.eval.audio_metrics.OUTPUTS', tmp_path)
    audio = np.arange(CANONICAL_SR * 10, dtype=np.int16)
    segments = [dict(segment_id=f'test_{index}', bucket=BUCKETS[index], raw_ced_music=0.25,
                     start_sec=index * 5, end_sec=(index + 1) * 5) for index in range(2)]
    models = {}
    for model_id, signal in [('raw', np.column_stack((audio, -audio))), ('candidate', audio)]:
        path = wav_path('test', model_id, CANONICAL_SR)
        path.parent.mkdir(parents=True)
        sf.write(path, signal, CANONICAL_SR, subtype='PCM_16')
        models[model_id] = [dict(segment=item, anomalies=dict(anomaly_tags=[], keep_for_lipsync=True))
                            for item in segments]
    folder = tmp_path / 'pack'
    counts = listening_pack('test', segments, models, folder)
    assert list(counts.values()) == [1, 1, 0, 0, 0]
    for record in read_rows(folder / 'manifest.jsonl', segments):
        start, end = bounds(record, CANONICAL_SR)
        for model_id, meta in record['clips'].items():
            data, rate = sf.read(folder / meta['path'], dtype='int16', always_2d=True)
            assert rate == CANONICAL_SR and np.array_equal(data[:, 0], audio[start:end])
            assert data.shape[1] == (2 if model_id == 'raw' else 1)


def test_live_raw_contract():
    segments = load_segments('live')
    assert 70 <= len(segments) <= 110
    directory = eval_dir('live', 'raw')
    meta = json.loads((directory / 'run_meta.json').read_text())
    assert meta['status'] == 'ok' and meta['segments'] == len(segments)
    assert meta['manifest_sha256'] == digest(OUTPUTS / 'manifest/live/segments.jsonl')
    assert meta['input_sha256'] == digest(wav_path('live', 'raw'))
    for name in STAGES:
        assert digest(directory / f'{name}.jsonl') == meta['output_sha256'][name]
    original = ROOT / 'data/audio/live_48k_stereo.wav'
    full = wav_path('live', 'raw', CANONICAL_SR)
    assert sf.info(full).frames == sf.info(original).frames == bounds(segments[-1], CANONICAL_SR)[1]
    assert sf.info(full).channels == 2 and sf.info(full).samplerate == CANONICAL_SR
    assert all(np.array_equal(before, after) for before, after in zip(
        sf.blocks(original, blocksize=CANONICAL_SR, dtype='int16'),
        sf.blocks(full, blocksize=CANONICAL_SR, dtype='int16'), strict=True))
    mono = sf.info(wav_path('live', 'raw'))
    assert mono.samplerate == EVAL_16K_SR and mono.channels == 1 and mono.frames * 3 == sf.info(full).frames
    assert enrich(segments, directory) == segments
    results = load_pillars(directory, segments)
    anomalies = read_rows(directory / 'anomalies.jsonl', segments)
    for segment, record, flags in zip(segments, results, anomalies, strict=True):
        activity = record['activity']
        assert activity['sync_lag_ms'] == activity['active_frame_truncation_rate'] == 0
        assert activity['sync_corr_peak'] == pytest.approx(1) and activity['rms_drop_db_vs_raw'] == 0
        assert 0 <= activity['ced_music_mean'] <= activity['ced_music_max'] <= 1
        assert all(np.isfinite(activity['ab_' + key]) for key in ('pq', 'pc', 'ce', 'cu'))
        assert all(record['asr'][key] == 0 for key in ('vs_raw_qwen_cer', 'vs_raw_del_rate', 'vs_raw_ins_rate'))
        assert record['nvasr']['nvasr_tag_counts'] == Counter(record['nvasr']['nvasr_tags'])
        assert flags == anomaly_record(segment, record, record, True)
    parse = json.loads((directory / 'omni_parse.json').read_text())
    assert parse['parsed'] == parse['segments'] == len(segments) and parse['parse_rate'] == 1
    selected = representatives(segments)
    assert len({row['segment_id'] for row in selected}) == sum(min(3, count) for count in
                                                               Counter(row['bucket'] for row in segments).values())
