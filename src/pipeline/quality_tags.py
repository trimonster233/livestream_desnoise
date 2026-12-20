"""Single source of truth for human-readable quality tags and 3-tier training classification (stdlib-only)."""
import json
from pathlib import Path

HARD_ALERTS = (
    'low_speaker_sim',
    'high_music_residual',
    'high_singing_residual',
    'high_instrument_residual',
    'onset_truncation',
    'offset_truncation',
    'empty_clean_asr',
    'omitted_streamer_speech',
)
SOFT_ALERTS = ('high_lip_drop',)
RISK_FLAGS = ('borderline_singing', 'low_face_coverage', 'cohost_overlap')
DROP_FLAGS = (
    'no_target_lip_activity',
    'singing_or_bgm_only',
    'refined_asd_empty',
    'speaker_mismatch_dropped',
    'singing_unverified_dropped',
)
INFO_FLAGS = (
    'multi_speaker_separated',
    'multi_face_solo',
    'campp_partial_mute',
    'cohost_speaker_muted',
    'bg_vocal_separated',
    'live_singing_vocal',
    'truncation_auto_repaired',
)

# severity in {'pass' (good/fixed), 'info' (neutral reference), 'bad' (hard issue -> review), 'drop' (auto-dropped)}.
TAG_META_ZH = {
    'no_target_lip_activity': ('无有效目标口型', 'drop'),
    'singing_or_bgm_only': ('纯唱歌或纯BGM', 'drop'),
    'refined_asd_empty': ('去噪后无有效口型', 'drop'),
    'speaker_mismatch_dropped': ('整段非主播声纹', 'drop'),
    'singing_unverified_dropped': ('清唱核验未通过·疑似原唱/进食', 'drop'),
    'low_face_coverage': ('人脸占比不足(<50%)', 'drop'),
    'borderline_singing': ('强伴唱临界高危', 'bad'),
    'cohost_overlap': ('多人重叠·建议过滤', 'bad'),
    'low_speaker_sim': ('声纹偏低·疑似残唱/变声', 'bad'),
    'high_music_residual': ('音乐残留偏高', 'bad'),
    'high_singing_residual': ('歌声残留偏高', 'bad'),
    'high_instrument_residual': ('伴奏乐器残留偏高', 'bad'),
    'onset_truncation': ('句首切字', 'bad'),
    'offset_truncation': ('句尾切字', 'bad'),
    'empty_clean_asr': ('清洗后转写为空', 'bad'),
    'omitted_streamer_speech': ('疑似漏句(遮挡)', 'bad'),
    'high_lip_drop': ('停顿偏多(仅供参考)', 'info'),
    'multi_speaker_separated': ('已做多人视听分离', 'pass'),
    'multi_face_solo': ('多人房单讲直通', 'pass'),
    'campp_partial_mute': ('已自动切除背景原唱', 'pass'),
    'cohost_speaker_muted': ('已自动切除连麦人声', 'pass'),
    'bg_vocal_separated': ('已做背景原唱分离', 'pass'),
    'live_singing_vocal': ('主播清唱提取', 'pass'),
    'truncation_auto_repaired': ('已自动补全切字', 'pass'),
}

TIER_META_ZH = {
    'clean': '✅ 可直接训练',
    'review': '⚠️ 异常·建议过滤',
    'drop': '❌ 已自动剔除',
}


def classify_segment_quality(route_row: dict, audit_row: dict | None = None) -> dict:
    """Classify any routed segment into one unambiguous training_tier: clean | review | drop."""
    flags = list(route_row.get('flags') or ())
    alerts = list((audit_row or {}).get('alerts') or ())
    is_drop = (not route_row.get('keep_for_training', False)) or str(route_row.get('route', '')).startswith('R_DROP')

    hard_issues, drop_reasons, info_notes = [], [], []
    for code in flags:
        zh, sev = TAG_META_ZH.get(code, (code, 'info'))
        if sev == 'drop':
            drop_reasons.append(zh)
        elif sev == 'bad':
            hard_issues.append(code)
        else:
            info_notes.append(zh)
    for code in alerts:
        zh, sev = TAG_META_ZH.get(code, (code, 'bad'))
        if sev == 'bad':
            if code not in hard_issues:
                hard_issues.append(code)
        else:
            if zh not in info_notes:
                info_notes.append(zh)

    if is_drop:
        tier = 'drop'
        reasons_zh = drop_reasons or ['自动剔除']
    elif hard_issues:
        tier = 'review'
        reasons_zh = [TAG_META_ZH.get(c, (c, 'bad'))[0] for c in hard_issues]
    else:
        tier = 'clean'
        reasons_zh = []

    return dict(
        training_tier=tier,
        tier_label_zh=TIER_META_ZH[tier],
        hard_issues=hard_issues,
        hard_issues_zh=reasons_zh,
        info_notes_zh=info_notes,
    )


def write_training_manifest(run_dir) -> Path:
    """Write a single-file training_manifest.jsonl with unambiguous training_tier for every segment."""
    run_dir = Path(run_dir)
    routed_path = run_dir / 'final_routed.jsonl'
    audit_path = run_dir / 'quality_audit.jsonl'
    rows = [json.loads(line) for line in routed_path.read_text(encoding='utf-8').splitlines() if line.strip()]
    audit_map = {}
    if audit_path.is_file():
        for line in audit_path.read_text(encoding='utf-8').splitlines():
            if line.strip():
                rec = json.loads(line)
                audit_map[rec['segment_id']] = rec

    out_path = run_dir / 'training_manifest.jsonl'
    lines = []
    for row in rows:
        cid = row['segment_id']
        aud = audit_map.get(cid)
        verdict = classify_segment_quality(row, aud)
        entry = dict(
            video_id=row['video_id'],
            segment_id=cid,
            start_sec=row['start_sec'],
            end_sec=row['end_sec'],
            duration_sec=row['duration_sec'],
            route=row['route'],
            content_type=(
                'singing' if row['route'] == 'R4_SINGING_VOCAL'
                else ('drop' if str(row['route']).startswith('R_DROP') else 'speech')
            ),
            training_tier=verdict['training_tier'],
            tier_label_zh=verdict['tier_label_zh'],
            hard_issues=verdict['hard_issues'],
            hard_issues_zh=verdict['hard_issues_zh'],
            info_notes_zh=verdict['info_notes_zh'],
            sv_raw_text=row.get('sv_text', ''),
            sv_clean_text=(aud or {}).get('asr', {}).get('sv_clean_text', ''),
            clean_relpath=(f"clean_segments/{row['video_id']}/{cid}.wav"
                           if not str(row['route']).startswith('R_DROP') else None),
        )
        lines.append(json.dumps(entry, ensure_ascii=False, allow_nan=False))
    out_path.write_text('\n'.join(lines) + ('\n' if lines else ''), encoding='utf-8')
    return out_path
