"""Deterministic, ordered routing from measured segment features."""
import math

NO_LIP = 'R_DROP_NO_LIP'
SINGING = 'R_DROP_SINGING_OR_BGM'
R0 = 'R0_CLEAN_PASSTHROUGH'
R1 = 'R1_STANDARD_SE'
R2 = 'R2_HEAVY_BGM_FLOW'
R3 = 'R3_AV_OVERLAP'
R4 = 'R4_SINGING_VOCAL'
KEEP = (R0, R1, R2, R3, R4)
ROUTES = (*KEEP, NO_LIP, SINGING)

LIVE_SING_MIN_SEED_RATIO = 0.25
LIVE_SING_MIN_ASD_MEAN = 0.0
LIVE_SING_MIN_OPENED_ASD_MEAN = 0.35
LIVE_SING_DIAR0_MIN_ASD_MEAN = 0.80
LIVE_SING_MIN_SEED_FRAMES = 25
LIVE_SING_MAX_SPEECH_WIN = 0.45


def route_segment(row):
    for key in ('valid_seed_ratio', 'ced_speech', 'ced_music', 'ced_singing', 'face_present_ratio',
                'visual_overlap_ratio', 'diarizen_overlap_ratio'):
        if not math.isfinite(row[key]) or not 0 <= row[key] <= 1:
            raise ValueError(f"{row.get('segment_id')}: {key}={row[key]}")
    rooms, bgm = row['room_face_count'], row['sv_has_bgm']
    if type(rooms) is not int or rooms < 1 or type(bgm) is not bool:
        raise ValueError(f"{row.get('segment_id')}: room_face_count={rooms}, sv_has_bgm={bgm}")
    diar_spk = row.get('diarizen_est_speakers')
    if diar_spk is not None and (type(diar_spk) is not int or diar_spk < 0):
        raise ValueError(f"{row.get('segment_id')}: diarizen_est_speakers={diar_spk}")
    speech, music, singing = row['ced_speech'], row['ced_music'], row['ced_singing']
    speech_max = row.get('ced_speech_max', speech)
    diar, visual = row['diarizen_overlap_ratio'], row['visual_overlap_ratio']
    mf_state = row.get('multi_face_state')
    flags = []
    if row['valid_seed_ratio'] < 0.02:
        route = NO_LIP
        flags.append('no_target_lip_activity')
    elif speech < 0.30 and speech_max < LIVE_SING_MAX_SPEECH_WIN and (music >= 0.20 or singing >= 0.015):
        asd_mean = row.get('asd_score_mean', -1.0)
        opened_asd_mean = row.get('opened_asd_score_mean', asd_mean)
        if (
            (diar_spk != 0 or asd_mean >= LIVE_SING_DIAR0_MIN_ASD_MEAN)
            and row['valid_seed_ratio'] >= LIVE_SING_MIN_SEED_RATIO
            and (asd_mean > LIVE_SING_MIN_ASD_MEAN or opened_asd_mean > LIVE_SING_MIN_OPENED_ASD_MEAN)
            and row.get('valid_seed_frame_count', LIVE_SING_MIN_SEED_FRAMES) >= LIVE_SING_MIN_SEED_FRAMES
        ):
            route = R4
            flags.append('live_singing_vocal')
        else:
            route = SINGING
            flags.append('singing_or_bgm_only')
    elif speech < 0.20 and (bgm or music >= 0.10) and diar_spk == 0:
        route = SINGING
        flags.append('singing_or_bgm_only')
    elif mf_state == 'overlap':
        route = R3
        flags.extend(['multi_speaker_separated', 'cohost_overlap'])
    elif mf_state == 'solo_target':
        if visual >= 0.02 or diar >= 0.08:
            route = R3
            flags.extend(['multi_speaker_separated', 'cohost_overlap'])
        elif not bgm and music < 0.08 and singing < 0.02:
            route = R0
            flags.append('multi_face_solo')
        elif music >= 0.35 or singing >= 0.08 or (bgm and music >= 0.25 and diar >= 0.10):
            route = R2
            flags.append('multi_face_solo')
        else:
            route = R1
            flags.append('multi_face_solo')
    elif (rooms >= 2 and (visual >= 0.05 or diar >= 0.08)) or (rooms == 1 and music < 0.10 and diar >= 0.15):
        route = R3
        flags.append('multi_speaker_separated')
    elif not bgm and music < 0.08 and singing < 0.02:
        route = R0
    elif music >= 0.35 or singing >= 0.08 or (bgm and music >= 0.25 and diar >= 0.10):
        route = R2
    else:
        route = R1
    borderline = 0.30 <= speech < 0.42 and music >= 0.25
    low = row['face_present_ratio'] < 0.50
    if borderline:
        flags.append('borderline_singing')
    if low:
        flags.append('low_face_coverage')
    content_type = 'singing' if route == R4 else ('speech' if route in KEEP else 'drop')
    return dict(row, route=route, content_type=content_type, flags=flags,
                borderline_singing=borderline, low_face_coverage=low,
                keep_for_training=route in KEEP and not low)
