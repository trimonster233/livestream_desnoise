"""Report only complete evaluations and export paired, lossless listening excerpts."""

import argparse
from collections import Counter
import csv
import json
from statistics import fmean

import numpy as np
import soundfile as sf

from .anomalies import (AGREEMENT_MARGIN, ASR_CER_LIMIT, CLEAN_CER_LIMIT, DELETION_LIMIT,
                        DRIFT_LIMIT_MS, DUAL_CER_LIMIT, FLAGS, MIN_DELETION_CHARS,
                        SEVERE_ARTIFACT_LEVEL, SHORT_RAW_CHARS, load_pillars, vocal_events)
from .audio_metrics import (ACTIVE_DBFS, BUCKETS, CANONICAL_SR, FRAME_MS, OUTPUTS,
                            TRUNCATION_DROP_DB, bounds, encode, eval_dir, identifier,
                            load_segments, read_rows, wav_path, write_rows)
from .eval_omni import ACTIVITIES
from .run_all_eval import digest, verify_evaluation


PACK_PER_BUCKET = 3
SPEECH_BUCKETS = (BUCKETS[0], BUCKETS[1], BUCKETS[3])
SPEECH_GROUP = 'non_singing_speech'
RUN_FIELDS = ('rtf', 'peak_vram_gb', 'native_sr', 'output_channels', 'fallback_used')
MODEL_LABELS = {
    'raw': 'M0', 'mel_roformer_big_beta6': 'M1', 'bs_roformer_sw': 'M2', 'bs_mamba2': 'M3',
    'mossformer2_se_48k': 'M4', 'zipenhancer_16k': 'M5', 'anyenhance_v1_45m': 'M6',
    'uvr_mdx_inst_hq3': 'M7', 'tfgridnet_urgent25': 'M8',
    'cascade_mel_roformer_mossformer48k': 'M9a', 'cascade_bs_roformer_sw_mossformer48k': 'M9b',
}
MEANS = {
    'activity': ('ced_music_mean', 'ced_music_max', 'ced_instrument_mean', 'ced_singing_mean',
                 'ced_speech_mean', 'ced_laughter_mean', 'ab_pq', 'ab_pc', 'ab_ce', 'ab_cu',
                 'rms_dbfs', 'rms_drop_db_vs_raw', 'sync_corr_peak', 'active_frame_truncation_rate'),
    'asr': ('sv_vs_qwen_cer', 'vs_raw_qwen_cer', 'vs_raw_del_rate', 'vs_raw_ins_rate',
            'align_word_count', 'align_speech_dur_sec'),
    'omni': ('bgm_level', 'artifact_level'),
}


def retention(rows, raw_by_id, events):
    fractions = []
    for row in rows:
        baseline = events(raw_by_id[row['segment']['segment_id']])
        if baseline:
            fractions.append(len(baseline & events(row)) / len(baseline))
    return (fmean(fractions) if fractions else None), len(fractions)


def summarize(model_id, bucket, rows, raw_by_id, run):
    result = dict(model_id=model_id, bucket=bucket, segments=len(rows),
                  seconds=round(sum(row['segment']['duration_sec'] for row in rows), 6))
    result.update({key: run[key] for key in RUN_FIELDS})
    for pillar, metrics in MEANS.items():
        for key in metrics:
            result[key] = fmean(row[pillar][key] for row in rows) if rows else None
    for name in ('sync_lag_ms', 'align_delta_start_ms', 'align_delta_end_ms'):
        pillar = 'activity' if name == 'sync_lag_ms' else 'asr'
        values = [abs(row[pillar][name]) for row in rows if row[pillar][name] is not None]
        result['mean_abs_' + name] = fmean(values) if values else None
        result['max_abs_' + name] = max(values, default=None)
        result['valid_' + name] = len(values)
    counts = Counter(tag for row in rows for tag in row['nvasr']['nvasr_tags'])
    extra = Counter(tag for row in rows for tag in row['nvasr']['nvasr_extra_tags'])
    result.update(nvasr_tag_counts=dict(counts), nvasr_extra_tag_counts=dict(extra), nvv_count=sum(counts.values()),
                  sv_bgm_count=sum('BGM' in row['nvasr']['sv_events'] for row in rows))
    result['sv_bgm_rate'] = result['sv_bgm_count'] / len(rows) if rows else None
    for prefix, events in (('nvv', vocal_events), ('nvasr_tag', lambda row: set(row['nvasr']['nvasr_tags']))):
        rate, eligible = retention(rows, raw_by_id, events)
        result[prefix + '_retention_rate_vs_raw'] = rate
        result[prefix + '_raw_segments'] = eligible
    levels = [row['omni']['bgm_level'] for row in rows]
    result['omni_bgm_zero_rate'] = fmean(level == 0 for level in levels) if levels else None
    result['omni_bgm_low_rate'] = fmean(level <= 1 for level in levels) if levels else None
    for key in ('has_bgm', 'bgm_has_singer_vocal', 'usable_for_lipsync'):
        count = sum(row['omni'][key] for row in rows)
        result[f'omni_{key}_count'] = count
        result[f'omni_{key}_rate'] = count / len(rows) if rows else None
    result['omni_activity_type'] = {kind: sum(row['omni']['activity_type'] == kind for row in rows)
                                    for kind in ACTIVITIES}
    for key in (*FLAGS, 'keep_for_lipsync'):
        result[key] = sum(row['anomalies'][key] for row in rows)
    return result


def representatives(segments):
    chosen = []
    for bucket in BUCKETS:
        members = sorted((row for row in segments if row['bucket'] == bucket),
                         key=lambda row: (row['raw_ced_music'], row['segment_id']))
        count = min(len(members), PACK_PER_BUCKET)
        for index in range(count):
            chosen.append(members[(2 * index + 1) * len(members) // (2 * count)])
    return chosen


def listening_pack(audio_id, segments, models, folder):
    chosen = representatives(segments)
    records = [dict(segment, sample_rate=CANONICAL_SR, clips={}) for segment in chosen]
    for model_id, rows in models.items():
        lookup = {row['segment']['segment_id']: row['anomalies'] for row in rows}
        path = wav_path(audio_id, model_id, CANONICAL_SR)
        with sf.SoundFile(path) as source:
            assert source.samplerate == CANONICAL_SR and source.subtype == 'PCM_16', path
            assert source.channels in (1, 2) and len(source) == bounds(segments[-1], CANONICAL_SR)[1], path
            for record in records:
                start, end = bounds(record, CANONICAL_SR)
                source.seek(start)
                data = source.read(end - start, dtype='int16', always_2d=True)
                assert data.shape == (end - start, source.channels), (path, record['segment_id'])
                relative = f"{record['bucket']}/{record['segment_id']}/{model_id}.flac"
                dest = folder / relative
                dest.parent.mkdir(exist_ok=True, parents=True)
                sf.write(dest, data, CANONICAL_SR, subtype='PCM_16')
                restored, sr = sf.read(dest, dtype='int16', always_2d=True)
                assert sr == CANONICAL_SR and np.array_equal(data, restored), dest
                flags = lookup[record['segment_id']]
                record['clips'][model_id] = dict(path=relative, channels=source.channels,
                                                anomaly_tags=flags['anomaly_tags'],
                                                keep_for_lipsync=flags['keep_for_lipsync'])
    write_rows(folder / 'manifest.jsonl', chosen, records)
    return {bucket: sum(row['bucket'] == bucket for row in records) for bucket in BUCKETS}


def table(headers, rows):
    def cell(value):
        if value is None:
            return '—'
        if type(value) is float:
            return f'{value:.4f}'
        return str(value).replace('|', r'\|').replace('\n', ' ')
    def line(values):
        return '| ' + ' | '.join(map(cell, values)) + ' |'
    return '\n'.join([line(headers), line(['---'] * len(headers)), *(line(row) for row in rows)])


def markdown(report):
    def group(key):
        return [row for row in report['metrics'] if row['bucket'] == key]

    def label(row):
        return MODEL_LABELS.get(row['model_id'], row['model_id'])

    totals = group('all')
    speech = group(SPEECH_GROUP)
    parts = [f"# 音频评测 · {report['audio_id']}",
             f"{totals[0]['segments']} 段，共 {totals[0]['seconds']:.3f} 秒。各模型共用 Raw 时间轴。"
             f"口型训练以 {' + '.join(SPEECH_BUCKETS)} 共 {speech[0]['segments']} 段为主。歌唱单独列出。",
             '各段等权，比例取值 0–1，— 表示没有可用观测。BGM 等级和是否有 BGM 分别取自 Omni 的独立字段。'
             'NVV 保留率合并 NVASR、SenseVoice、Omni 和 CED 的副语言事件，严格保留率只用 Multilingual-NVASR 的 13 类标签。'
             '两者分别在 Raw 非空段上按事件类别去重，计算每段命中 Raw 类别的比例后取均值。新增事件不抵消丢失。'
             'CER 和删除率以自动转写为参照，插入较多时 CER 可超过 1。对齐起点仅在两侧均有对齐时统计，时间单位为 ms。',
             '## 模型与全轨去噪开销',
             table(('编号', '模型', 'RTF', '峰值显存 GB', '原生 Hz', '输出声道', '替代模型', 'Omni 解析率'),
                   ([label(row), row['model_id'], row['rtf'], row['peak_vram_gb'], row['native_sr'],
                     row['output_channels'], row['fallback_used'].split(' (')[0] if row['fallback_used'] else None,
                     report['runs'][row['model_id']]['omni_parse']['parse_rate']] for row in totals))]

    def comparison(title, rows):
        first = rows[0]
        parts.append(f"{title} · {first['segments']} 段")
        if not first['segments']:
            parts.append('本次 Raw 没有判入该桶的片段，无法估计该桶性能。')
            return
        parts.append(f"Raw 有副语言事件 {first['nvv_raw_segments']} 段，有严格标签 {first['nvasr_tag_raw_segments']} 段。")
        parts.append(table(('模型', 'BGM=0', 'BGM≤1', '有 BGM', '背景歌声', 'CED 音乐', 'SV BGM', 'NVV 次数',
                            'NVV 保留率', '严格保留率', '保留段数'),
                           ([label(row), row['omni_bgm_zero_rate'], row['omni_bgm_low_rate'],
                             row['omni_has_bgm_rate'], row['omni_bgm_has_singer_vocal_rate'], row['ced_music_mean'],
                             row['sv_bgm_rate'], row['nvv_count'], row['nvv_retention_rate_vs_raw'],
                             row['nvasr_tag_retention_rate_vs_raw'], row['keep_for_lipsync']] for row in rows)))
        parts.append(table(('模型', 'PQ', 'PC', 'SV vs Qwen CER', 'CER vs Raw', '删除率', '平均绝对延迟',
                            '最大绝对延迟', '起点绝对差均值', '有效起点数', '截断率'),
                           ([label(row), row['ab_pq'], row['ab_pc'], row['sv_vs_qwen_cer'], row['vs_raw_qwen_cer'],
                             row['vs_raw_del_rate'], row['mean_abs_sync_lag_ms'], row['max_abs_sync_lag_ms'],
                             row['mean_abs_align_delta_start_ms'], row['valid_align_delta_start_ms'],
                             row['active_frame_truncation_rate']] for row in rows)))

    comparison('## 非歌唱语音主目标 · Non-Singing Speech Target · B1+B2+B4', speech)
    comparison('## 全部片段 · All', totals)
    comparison(f'## 歌唱 · Singing · {BUCKETS[4]}', group(BUCKETS[4]))
    parts.append('## 其余分桶结果')
    for bucket in BUCKETS[:-1]:
        comparison('### ' + bucket, group(bucket))
    parts.extend(['## 异常汇总',
                  '同一段可命中多个标记。保留段数要求所有标记为否且 Omni 判定可用于口型训练。'
                  'Raw 不计算去噪残留、相对退化和副语言丢失标记，因此其保留段数与候选的筛选条件不同。'])
    for title, rows in [('非歌唱语音 B1+B2+B4', speech), ('全部片段', totals)]:
        parts.append(f"### {title} · {rows[0]['segments']} 段")
        parts.append(table(('异常标记', *map(label, rows)),
                           ([key, *(row[key] for row in rows)] for key in (*FLAGS, 'keep_for_lipsync'))))
    parts.extend([
        f'同步漂移指绝对延迟 >{DRIFT_LIMIT_MS} ms。截断率统计 {FRAME_MS} ms 帧中 Raw ≥{ACTIVE_DBFS} dBFS '
        f'且衰减 ≥{TRUNCATION_DROP_DB} dB 的活跃帧占比。Omni 伪影等级 ≥{SEVERE_ARTIFACT_LEVEL} 触发伪影标记。',
        'ASR 异常满足下列任一条件即触发。\n\n'
        f'- 属于 B3 或 Raw ≤{SHORT_RAW_CHARS} 字，同时候选超过 {SHORT_RAW_CHARS} 字。\n'
        f'- 属于 B4 且候选对 Raw CER >{CLEAN_CER_LIMIT:.0%}。\n'
        f'- Raw ≥{MIN_DELETION_CHARS} 字且删除率 >{DELETION_LIMIT:.0%}。\n'
        f'- 候选对 Raw CER >{ASR_CER_LIMIT:.0%}，且候选双引擎 CER 超过 Raw 双引擎 CER + {AGREEMENT_MARGIN:.2f} '
        f'或超过 {DUAL_CER_LIMIT:.0%}。两种双引擎条件都以候选对 Raw CER 超限为前提。',
        '## 全轨识别、对齐与质量补充',
        table(('模型', '插入率', '终点绝对差均值', 'CE', 'CU', '相关峰'),
              ([label(row), row['vs_raw_ins_rate'], row['mean_abs_align_delta_end_ms'], row['ab_ce'],
                row['ab_cu'], row['sync_corr_peak']] for row in totals)),
        '## 声音事件与语义',
        table(('模型', 'NVV 13 类计数', '词表外（另计）', *ACTIVITIES),
              ([label(row), encode(row['nvasr_tag_counts']), encode(row['nvasr_extra_tag_counts']),
                *row['omni_activity_type'].values()] for row in totals)),
        '## 配对试听包',
        f"按 Raw CED 音乐分数分层选取，每桶最多 {PACK_PER_BUCKET} 段。各模型使用相同时间范围。"
        f"共 {sum(report['listening'].values())} 组 × {len(totals)} 个模型，"
        f"{sum(report['listening'].values()) * len(totals)} 个 [48 kHz PCM16 FLAC 片段](listening_pack/manifest.jsonl)。",
        table(('分桶', '总段数', '配对组数', 'FLAC 数'),
              ([bucket, report['buckets'][bucket], count, count * len(totals)]
               for bucket, count in report['listening'].items())),
        '## 暂未评测 / 镜像替换说明', '### 暂未评测或延期'])
    pending = report['skipped'] + report['pending']
    parts.append(table(('模型', '来源', '原因', '大小 GB'),
                       ([row['model_id'], row.get('source'), row['reason'], row.get('size_gb')]
                        for row in pending)) if pending else '无。')
    parts.append('### 已通过镜像或替代模型完成')
    parts.append(table(('模型', '实际来源', '替代记录'),
                       ([row['model_id'], row['source'], row['fallback_used']]
                        for row in report['resolved'])) if report['resolved'] else '无。')
    return '\n\n'.join(parts) + '\n'


def build_report(audio_id):
    segments = load_segments(audio_id)
    root = OUTPUTS / 'denoised' / audio_id
    report_dir = OUTPUTS / 'reports' / audio_id
    manifest_hash = digest(OUTPUTS / 'manifest' / audio_id / 'segments.jsonl')
    skipped = [row for path in sorted(root.glob('skipped_models*.jsonl')) for row in read_rows(path)]
    report = dict(audio_id=audio_id, manifest_sha256=manifest_hash, pending=[], resolved=[], runs={},
                  buckets={bucket: sum(item['bucket'] == bucket for item in segments) for bucket in BUCKETS},
                  metrics=[])
    models = {}
    raw_by_id = {}
    groups = {'all': BUCKETS, SPEECH_GROUP: SPEECH_BUCKETS, **{key: (key,) for key in BUCKETS}}
    names = {entry.name for parent in (root, OUTPUTS / 'eval' / audio_id)
             for entry in parent.iterdir() if entry.is_dir() and not entry.name.startswith('.')}
    ordered = [name for name in MODEL_LABELS if name in names] + sorted(names - MODEL_LABELS.keys())
    for name in ordered:
        directory = eval_dir(audio_id, name)
        meta_path = directory / 'run_meta.json'
        status = json.loads(meta_path.read_text()) if meta_path.exists() else None
        if status and status['status'] != 'ok':
            report['pending'].append(dict(model_id=name, reason='eval_' + status['status']))
            continue
        if not status:
            report['pending'].append(dict(model_id=name, reason='not_evaluated'))
            continue
        verify_evaluation(audio_id, name, segments)
        meta = json.loads((root / name / 'run_meta.json').read_text())
        assert meta['status'] == 'ok' and meta['model_id'] == name and meta['audio_id'] == audio_id, meta
        pillars = load_pillars(directory, segments)
        anomalies = read_rows(directory / 'anomalies.jsonl', segments)
        parse = json.loads((directory / 'omni_parse.json').read_text())
        assert parse['parsed'] == parse['segments'] == len(segments), directory
        run = {key: meta[key] for key in RUN_FIELDS}
        report['runs'][name] = dict(source=meta['model_source'], omni_parse=parse, **run)
        if meta['fallback_used'] or any(item['model_id'] == name for item in skipped):
            report['resolved'].append(dict(model_id=name, source=meta['model_source'],
                                           fallback_used=meta['fallback_used']))
        rows = [dict(values, segment=segment, anomalies=flags)
                for segment, values, flags in zip(segments, pillars, anomalies, strict=True)]
        models[name] = rows
        if name == 'raw':
            raw_by_id = {row['segment']['segment_id']: row for row in rows}
        assert raw_by_id, f'{audio_id}: Raw evaluation is required before {name}'
        for group, buckets in groups.items():
            members = [row for row in rows if row['segment']['bucket'] in buckets]
            report['metrics'].append(summarize(name, group, members, raw_by_id, run))
    assert 'raw' in models, f'{audio_id}: Raw evaluation is required'
    report['skipped'] = [row for row in skipped if row['model_id'] not in models]
    report['listening'] = listening_pack(audio_id, segments, models, report_dir / 'listening_pack')
    (report_dir / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
                                             + '\n', encoding='utf-8')
    with (report_dir / 'summary.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(report['metrics'][0]))
        writer.writeheader()
        for row in report['metrics']:
            writer.writerow({key: encode(value) if isinstance(value, dict) else value for key, value in row.items()})
    (report_dir / 'summary.md').write_text(markdown(report), encoding='utf-8')
    print(report_dir, 'models:', list(models), 'listening:', report['listening'])
    return report


if __name__ == '__main__':
    options = argparse.ArgumentParser()
    options.add_argument('--audio-id', type=identifier, default='live')
    build_report(options.parse_args().audio_id)
