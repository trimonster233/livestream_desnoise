"""Build an offline-capable listening workbench from an evaluated audio pack."""

import argparse
from collections import defaultdict
from html import escape
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote


OUTPUTS = Path(__file__).resolve().parents[2] / "outputs"
# In listening order. The first six models form the default live audition.
LABELS = {
    "raw": "M0", "tfgridnet_urgent25": "M8", "zipenhancer_16k": "M5",
    "mossformer2_se_48k": "M4", "mel_roformer_big_beta6": "M1", "uvr_mdx_inst_hq3": "M7",
    "bs_roformer_sw": "M2", "bs_mamba2": "M3", "anyenhance_v1_45m": "M6",
    "cascade_mel_roformer_mossformer48k": "M9a", "cascade_bs_roformer_sw_mossformer48k": "M9b",
    "urgent26_bsrnn_48k": "N1", "urgent26_bsrnn_flow_48k": "N2", "dnr_v3_bandit2": "N3",
    "zipenhancer_mossformer_sr48k": "N4a", "zipenhancer_lavasr48k": "N4b",
    "clapsep": "N5", "usef_tfgridnet": "N6", "usef_tfgridnet_sr48k": "N6+",
    "av_mossformer2_tse_16k": "N7", "av_mossformer2_tse_sr48k": "N7+",
    "tfgridnet_urgent25_asd_gate": "H1", "urgent26_flow_asd_gate": "H2",
    "cascade_tfgridnet_avtse_asd": "H3",
}
CORE = tuple(LABELS)[:6]
ROUND2_CORE = ("raw", "tfgridnet_urgent25", "urgent26_bsrnn_flow_48k", "dnr_v3_bandit2",
               "av_mossformer2_tse_sr48k", "tfgridnet_urgent25_asd_gate", "urgent26_flow_asd_gate",
               "cascade_tfgridnet_avtse_asd")
RECOMMENDED = {"tfgridnet_urgent25", "zipenhancer_16k"}
BUCKET_NAMES = {
    "B1_speech_bgm": "说话 · 配乐", "B2_paralinguistic_bgm": "副语言 · 配乐",
    "B3_pure_bgm": "纯背景音乐", "B4_clean_speech": "纯净语音", "B5_singing_bgm": "歌唱 · 配乐",
    "H1_bg_singing_only": "H1 · 纯背景原唱（主播闭嘴）",
    "H2_speech_over_bg_singing": "H2 · 说话叠加背景原唱",
    "H3_multi_speaker_costream": "H3 · 多人连麦串音（左屏目标）",
    "H4_paralinguistic_bgm": "H4 · 副语言 + BGM",
    "H5_pure_inst_or_clean": "H5 · 纯伴奏 / 干净锚点",
}
ASD_FIELDS = ("face_present_ratio", "lip_active_ratio", "asd_score_mean", "non_lip_audio_leak_ratio",
              "lip_active_audio_drop_ratio", "video_lip_usable")
FIELDS = {
    "activity": ("rms_dbfs", "ced_music_mean", "ab_pq", "ab_pc"),
    "asr": ("qwen_asr_text",), "nvasr": ("nvasr_tags",),
    "omni": ("has_bgm", "bgm_has_singer_vocal", "bgm_level", "reason_zh"),
    "anomalies": ("keep_for_lipsync", "anomaly_tags"),
}


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def validate_media(root, path, suffix, sid):
    if isinstance(path, str):
        relative = Path(path)
        if not relative.is_absolute() and ".." not in relative.parts and relative.suffix.lower() == suffix:
            file = (root / relative).resolve()
            if file.is_relative_to(root) and file.is_file():
                return
    raise ValueError(f"Invalid {suffix[1:].upper()} path for {sid}: {path}")


def audition_gain(model_gain, rms):
    if model_gain is not None:
        return max(-12, min(24, model_gain))
    return max(-6, min(20, -24 - rms)) if rms is not None else None


def load_pack(audio_id, outputs):
    report = outputs / "reports" / audio_id
    folder = report / "listening_pack"
    summary = json.loads((report / "summary.json").read_text(encoding="utf-8"))
    segments = read_rows(folder / "manifest.jsonl")
    if summary["audio_id"] != audio_id or any(s["audio_id"] != audio_id for s in segments):
        raise ValueError("Audio ID mismatch in summary or listening pack")
    by_id = {s["segment_id"]: s for s in segments}
    if len(by_id) != len(segments):
        raise ValueError("Duplicate segment ID in listening pack")
    present = {mid for s in segments for mid in s["clips"]}
    ordered = [mid for mid in LABELS if mid in present] + sorted(present - LABELS.keys())
    default_core = CORE if audio_id == "live" else ROUND2_CORE
    models = {}
    for mid in ordered:
        run = summary["runs"][mid]
        models[mid] = {k: run[k] for k in ("native_sr", "rtf")}
        models[mid]["label"] = LABELS.get(mid, mid)
        models[mid]["core"] = run["core"] if isinstance(run.get("core"), bool) else mid in default_core
        models[mid]["recommended"] = (run["recommended"] if isinstance(run.get("recommended"), bool)
                                      else mid in RECOMMENDED)
        models[mid]["active_speech_gain_db"] = run.get("active_speech_gain_db")
        models[mid]["lip_to_nonlip_contrast_db"] = run.get("lip_to_nonlip_contrast_db")
        description = {"uvr_mdx_inst_hq3": "基线", "anyenhance_v1_45m": "生成式"}.get(mid, "")
        if mid == "bs_mamba2" and "scnet_xl" in (run.get("fallback_used") or "").lower():
            description = "SCNet-XL"
        models[mid]["description"] = run["description"] if run.get("description") is not None else description
        needed = {sid for sid, s in by_id.items() if mid in s["clips"]}
        directory = outputs / "eval" / audio_id / mid
        sources = FIELDS.copy()
        if (directory / "video_asd.jsonl").exists():
            sources["video_asd"] = ASD_FIELDS
        for name, fields in sources.items():
            path = directory / f"{name}.jsonl"
            seen = set()
            for row in read_rows(path):
                sid = row["segment_id"]
                if sid in needed:
                    if sid in seen:
                        raise ValueError(f"{path}: duplicate {sid}")
                    seen.add(sid)
                    clip = by_id[sid]["clips"][mid]
                    clip.update({k: row[k] for k in fields})
                    if name == "video_asd":
                        clip.update({k: row.get(k) for k in ("cal_non_lip_leak", "cal_lip_drop")})
                    if name in ("anomalies", "video_asd") and row.get("no_target_lip_activity"):
                        clip["no_target_lip_activity"] = True
            if needed - seen:
                raise ValueError(f"{path}: missing {sorted(needed - seen)}")
    root = folder.resolve()
    for seg in segments:
        if "video_path" in seg:
            validate_media(root, seg["video_path"], ".mp4", seg["segment_id"])
        for mid, clip in seg["clips"].items():
            validate_media(root, clip["path"], ".flac", seg["segment_id"])
            clip["gain_db"] = audition_gain(models[mid]["active_speech_gain_db"], clip["rms_dbfs"])
        seg["clips"] = {mid: seg["clips"][mid] for mid in models if mid in seg["clips"]}
    return {"audio_id": audio_id, "models": models, "segments": segments}


def h(value):
    return escape(str(value), quote=True)


def num(value, decimals=2):
    return "—" if value is None else f"{value:.{decimals}f}"


def tags(values):
    return " · ".join(values) if values else "无"


def chip(value, style=""):
    return f'<span class="chip {style}">{h(value)}</span>'


def model_row(mid, model, clip, raw):
    keep = clip["keep_for_lipsync"]
    status = {True: "PASS", False: "FILTER", None: "—"}[keep]
    chips = [
        chip(f"口型 {status}", "pass" if keep else "filter"),
        chip(f"BGM={num(clip['bgm_level'], 0)}"),
        chip("背景歌声", "filter") if clip["bgm_has_singer_vocal"] else "",
        chip(f"CED音乐 {num(clip['ced_music_mean'], 3)}"),
        chip(f"PQ/PC {num(clip['ab_pq'])} / {num(clip['ab_pc'])}"),
        chip(f"RMS {num(clip['rms_dbfs'])} dBFS"),
        '<span class="chip gain"></span>',
        chip(f"NVASR {tags(clip['nvasr_tags'])}"),
    ]
    if "lip_active_audio_drop_ratio" in clip:
        leak = clip["cal_non_lip_leak"]
        if leak is None:
            chips.append(chip(f"闭嘴漏音 {num(clip['non_lip_audio_leak_ratio'], 3)}"))
        else:
            chips.append(chip(f"闭嘴漏音（校准） {num(leak, 3)}"))
        drop = clip["cal_lip_drop"]
        if drop is None:
            chips.append(chip(f"唇动时丢音 {num(clip['lip_active_audio_drop_ratio'], 3)}"))
        else:
            chips.append(chip(f"唇动时丢音（校准） {num(drop, 3)}"))
    contrast = model["lip_to_nonlip_contrast_db"]
    if contrast is not None:
        chips.append(chip(f"唇动/闭嘴电平差 {num(contrast, 1)} dB"))
    transcript = clip["qwen_asr_text"]
    changed = transcript != raw["qwen_asr_text"]
    difference = '<span class="delta">与 Raw 不同</span>' if changed else ""
    anomaly_chips = " ".join(chip(tag, "filter") for tag in clip["anomaly_tags"]) or chip("无")
    star = " ★" if model["recommended"] else ""
    label = h(model["label"])
    path = h(quote(clip["path"], safe="/"))
    hidden = "" if model["core"] else " hidden"
    return f"""
    <div class="model-row" data-model="{h(mid)}"{hidden}>
      <div class="strip">
        <div class="model-title"><b class="code">{label}{star}</b> <strong>{h(mid)}</strong>
          <small>{h(model['description'])}</small>
          <div class="specs">{chip(f"原生 {num(model['native_sr'], 0)} Hz")} {chip(f"RTF {num(model['rtf'], 4)}")}</div>
        </div>
        <audio controls preload="metadata" src="{path}" aria-label="{h(mid)} 试听"></audio>
        <button type="button" class="listen">▶ 同刻切听</button>
      </div>
      <div class="chips">{''.join(chips)}</div>
      <p class="asr"><span>Qwen3-ASR</span> {difference} {h(transcript or '（空）')}</p>
      <details><summary>Omni 判定与异常 <small>· {len(clip['anomaly_tags'])} 项异常</small></summary>
        <p>{h(clip['reason_zh'] or '—')}</p><div class="chips tags">异常标签 {anomaly_chips}</div>
      </details>
    </div>"""


def segment_bucket(segment):
    bucket = segment["bucket"]
    if bucket.partition("_")[0] in ("H1", "H2", "H3", "H4", "H5"):
        return bucket
    return segment.get("v2_bucket") or bucket


def segment_card(s, models):
    sid, bucket = h(s["segment_id"]), h(segment_bucket(s))
    raw = s["clips"]["raw"]
    yes_no = {True: "有", False: "无", None: "—"}
    indicators = " ".join(chip(f"{label} {yes_no[raw[key]]}")
                          for label, key in [("背景音乐", "has_bgm"), ("背景歌声", "bgm_has_singer_vocal")])
    # Visual activity is measured on the source video, even for candidate ASD files.
    asd = next((clip for clip in s["clips"].values() if "lip_active_ratio" in clip), None)
    if asd:
        usable = {True: "是", False: "否", None: "—"}[asd["video_lip_usable"]]
        indicators += " " + " ".join([
            chip(f"唇动占比 {num(asd['lip_active_ratio'], 3)}"),
            chip(f"ASD 均分 {num(asd['asd_score_mean'], 3)}"),
            chip(f"口型可用 {usable}"),
        ])
    if s.get("no_target_lip_activity") or any(
        clip.get("no_target_lip_activity") or "no_target_lip_activity" in clip["anomaly_tags"]
        for clip in s["clips"].values()
    ):
        indicators += " " + chip("过滤 · 无目标唇动（no_target_lip_activity）", "filter")
    source = chip(s["source_id"]) if s.get("source_id") else ""
    note = f'<p class="segment-note">{h(s["note"])}</p>' if s.get("note") else ""
    video = ""
    if "video_path" in s:
        path = h(quote(s["video_path"], safe="/"))
        video = f'<video muted playsinline preload="metadata" controls src="{path}" aria-label="{sid} 口型对照"></video>'
    rows = "".join(model_row(mid, models[mid], clip, raw) for mid, clip in s["clips"].items())
    options = "".join(f'<option value="{h(mid)}">{h(models[mid]["label"])} · {h(mid)}</option>'
                      for mid in s["clips"])
    return f"""
    <article id="seg-{sid}" data-segment="{sid}" data-bucket="{bucket}">
      <header class="segment-head{' with-video' if video else ''}"><div>
        <div class="section-heading"><div><div class="bucket-title">{bucket}</div> {source}<h2>{sid}</h2>{note}</div>
          <button class="reset" type="button">↺ 一键重置本段进度到 0s</button></div>
        <div class="meta"><b>{num(s['start_sec'])} – {num(s['end_sec'])} s</b>
          <span>{num(s['duration_sec'])} 秒</span> {indicators}</div>
        <p class="raw-text"><span>Raw · Qwen3-ASR</span> {h(raw['qwen_asr_text'] or '（空）')}</p>
        <small>Raw · NVASR　{h(tags(raw['nvasr_tags']))}</small>
      </div>{video}</header>
      {rows}
      <footer><label>本段首选模型<select><option value="">尚未选择</option>{options}</select></label>
        <label>听感笔记<textarea rows="2" placeholder="记录口型同步、背景残留或人声变化…"></textarea></label>
        <small class="saved" role="status"></small>
      </footer>
    </article>"""


def render_page(data):
    audio_id, models, segments = data["audio_id"], data["models"], data["segments"]
    buckets = defaultdict(list)
    for s in segments:
        buckets[segment_bucket(s)].append(s)
    tabs, jumps = [], []
    for bucket, group in buckets.items():
        tabs.append(f'<button type="button" data-filter="{h(bucket)}" aria-pressed="false">{h(bucket)}</button>')
        links = " ".join(f'<a href="#seg-{h(s["segment_id"])}">{h(s["segment_id"])}</a>' for s in group)
        title = h(BUCKET_NAMES.get(bucket, bucket))
        jumps.append(f'<tr><th scope="row">{title}</th><td>{links}</td><td>{len(group)}</td></tr>')
    checks, recs = [], []
    for mid, model in models.items():
        label = h(model["label"])
        checked = " checked" if model["core"] else ""
        checks.append(f'<label><input type="checkbox" value="{h(mid)}"{checked}>{label} · {h(mid)}</label>')
        if model["recommended"]:
            rate = model["native_sr"]
            sample_rate = f" ({rate / 1000:g}kHz)" if rate is not None else ""
            recs.append(f'<b class="rec">★ {label} {h(mid)}{sample_rate}</b>')
    count = len(segments)
    clip_count = sum(len(s["clips"]) for s in segments)
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    cards = "".join(segment_card(s, models) for s in segments)
    core_names = " + ".join("Raw" if mid == "raw" else model["label"] for mid, model in models.items() if model["core"])
    video_switch = ('<label><input id="video-sync" type="checkbox" checked>联动视频口型对比</label>'
                    if any("video_path" in s for s in segments) else "")
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{h(audio_id)} · A/B 试听工作台</title><style>{CSS}</style></head><body><main>
<header class="mast"><div class="crumb"><i class="signal" aria-hidden="true"><i></i><i></i><i></i><i></i><i></i></i>
 音频评测 <span>/</span> {h(audio_id)}</div><button type="button" id="export">↓ 导出听感记录 JSON</button></header>
<section class="overview"><div><h1>A/B 试听工作台</h1>
<p class="totals">{h(audio_id)} <span> / </span><b>{count}</b> 个代表片段 <span> / </span><b>{clip_count}</b> 条 FLAC</p>
<div class="rec-list">{''.join(recs)}</div></div>
<div class="jump"><table><caption>片段速览</caption><thead><tr><th>分组</th><th>跳至片段</th><th>段数</th></tr></thead>
<tbody>{''.join(jumps)}</tbody></table></div></section>
<section class="controls" aria-label="试听设置">
<nav aria-label="片段分组"><button type="button" data-filter="" aria-pressed="true">全部 ({count})</button>{''.join(tabs)}</nav>
<div class="settings"><div class="views"><b>模型视图</b><button id="core" aria-pressed="true">核心对比 ({h(core_names)})</button>
<button id="all" aria-pressed="false">全部 {len(models)} 组模型</button></div>
<details class="custom"><summary>自选模型</summary><div id="checks">{''.join(checks)}</div></details></div>
<div class="switches"><label><input id="norm" type="checkbox" checked>等响度归一化试听 <small>−24 dBFS</small></label>
<label><input id="sync" type="checkbox" checked>同时间点无缝切换</label>
{video_switch}<small><kbd>Space</kbd> 播放 / 暂停　<kbd>1–9</kbd> 切换本段可见模型</small></div>
<div id="notice" role="status"></div></section>
<div id="cards">{cards}</div></main>
<script type="application/json" id="pack-data">{payload}</script><script>{JS}</script></body></html>
"""


CSS = """
:root{color-scheme:dark;--bg:#101415;--panel:#191e20;--line:#354042;--text:#edf1ee;--muted:#a4b4af;
 --mint:#a5e5bf;--gold:#eac184;--mono:ui-monospace,SFMono-Regular,Consolas,monospace}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font:15px/1.55 system-ui,"PingFang SC","Microsoft YaHei",sans-serif}
main{width:min(1440px,100%);padding:0 clamp(14px,4vw,64px) 48px;margin:auto}
button,select,textarea{font:inherit;color:inherit}
button,select,textarea,kbd{border:1px solid var(--line);border-radius:6px;background:#232b2c}
button,select{cursor:pointer;padding:6px 12px}button:hover,summary:hover,a:hover{color:var(--mint)}
button:focus-visible,a:focus-visible,summary:focus-visible,input:focus-visible,select:focus-visible,textarea:focus-visible{
 outline:2px solid var(--mint);outline-offset:3px}
button[aria-pressed=true]{background:var(--mint);border-color:var(--mint);color:#15291d;font-weight:650}
h1,h2,p{margin:0}h1{font-size:clamp(32px,3.2vw,52px);line-height:1.2;letter-spacing:-.045em}
h2{font:650 clamp(23px,2vw,32px)/1.35 var(--mono);letter-spacing:-.04em}
small,summary,.totals,.meta,.specs,.tags,.asr span,.raw-text span,.switches small{color:var(--muted)}
.mast,.crumb,.section-heading,.meta,.specs,.settings,.views,.switches,.rec-list,.chips,nav{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.mast,.section-heading,.settings{justify-content:space-between}
.mast{padding:16px 0;border-bottom:1px solid var(--line)}.crumb{gap:14px;font-weight:650}.crumb span{color:#657770}
.signal{display:inline-flex;height:28px;width:32px;align-items:center;gap:2px;justify-content:center;background:var(--mint);border-radius:5px}
.signal i{width:2px;height:8px;background:#214a32}.signal i:nth-child(even){height:14px}.signal i:nth-child(3){height:20px}
.overview{display:grid;grid-template-columns:1fr minmax(405px,.95fr);gap:24px;align-items:center;padding:32px 0}
.totals{margin:12px 0 18px}.totals span{margin:0 5px;color:#657770}.totals b{color:var(--text)}
.rec{font:600 12px/1.4 var(--mono);background:#233329;color:var(--mint);border:1px solid #415e49;padding:5px 8px;border-radius:4px}
.jump{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:12px 16px}
table{border-collapse:collapse;width:100%;font-size:13px}caption{text-align:left;font-weight:700;margin-bottom:6px}
th,td{text-align:left;padding:4px;border-top:1px solid var(--line)}thead th{font-size:11px;color:var(--muted);font-weight:500}
td:last-child,th:last-child{text-align:right}td a{font:12px var(--mono);color:var(--mint);display:inline-block;padding:3px;text-underline-offset:3px}
.controls,article{border:1px solid var(--line);border-radius:12px;background:var(--panel)}
.controls{padding:14px 18px;margin-bottom:22px}.controls nav{border-bottom:1px solid var(--line);padding-bottom:12px}
nav button{font:13px/1.6 var(--mono)}.settings{margin:12px 0}.views,.switches{gap:9px 14px}
.views b{font-size:13px;color:var(--muted)}.views button,.switches label,#checks label{font-size:13px}
input[type=checkbox]{accent-color:var(--mint);width:16px;height:16px;margin:0}
label:has(input){display:inline-flex;align-items:center;gap:7px;cursor:pointer}
summary{cursor:pointer;font-size:13px}.custom[open]{width:100%}#checks{padding-top:8px;display:flex;gap:8px 18px;flex-wrap:wrap}
.switches{border-top:1px solid var(--line);padding-top:12px}.switches>small{margin-left:auto}kbd{font:12px var(--mono);padding:2px 4px}
#notice:not(:empty){color:var(--gold);margin-top:8px}
article{overflow:hidden;margin-bottom:24px;scroll-margin:12px}
.segment-head,footer{padding:18px 22px;background:#202829}.bucket-title{display:inline-block;background:#273a32;color:var(--mint);
 padding:2px 7px;border-radius:4px;font:12px/1.6 var(--mono);margin-bottom:5px}.reset{font-size:13px}
.meta{margin:8px 0;font-size:13px}.meta b,.code,.chip{font-family:var(--mono)}.meta b{color:var(--text)}
.with-video{display:grid;grid-template-columns:minmax(0,1fr) minmax(180px,32%);align-items:center;gap:16px}
.with-video video{width:100%;max-height:250px;object-fit:contain;background:#000;border-radius:6px}
.segment-note{color:var(--muted);overflow-wrap:anywhere}
.raw-text span,.asr span{font:12px var(--mono);margin-right:.5em}.raw-text{margin:8px 0 3px}
.model-row{padding:14px 22px;border-top:1px solid var(--line);border-left:3px solid transparent}
.model-row.current{border-left-color:var(--mint);background:#1c2824}
.strip{display:grid;align-items:center;grid-template-columns:minmax(200px,1fr) minmax(220px,.9fr) auto;gap:14px}
.model-title{overflow-wrap:anywhere}.code{color:var(--mint);margin-right:5px}.specs{margin-top:5px}
audio{width:100%;height:36px}.listen{color:var(--mint);font-size:13px;border-color:#486152}
.chips{gap:5px;margin:9px 0}.chip{padding:2px 7px;background:#242d2e;border-radius:4px;font-size:11.5px;color:#c4d0cb;overflow-wrap:anywhere}
.chip.pass,.chip.gain{color:var(--mint);background:#24372d}.chip.filter,.asr .delta{color:var(--gold);background:#392f24}
.asr{font-size:14px}.asr .delta{padding:1px 5px;font-size:11px}.model-row details{margin-top:5px}.model-row details p{font-size:13px;margin:5px 0}
footer{display:grid;grid-template-columns:minmax(185px,.4fr) 1fr;gap:8px 16px;border-top:1px solid var(--line)}
footer label{display:grid;align-content:start;gap:5px;font-size:13px}textarea,select{width:100%;min-width:0;padding:8px}
textarea{resize:vertical}footer small:not(:empty){grid-column:1/-1}[hidden],.saved:empty{display:none!important}
@media(max-width:960px){.overview{grid-template-columns:1fr 1fr}.strip{grid-template-columns:minmax(180px,1fr) minmax(155px,1fr) auto}}
@media(max-width:740px){.overview{grid-template-columns:1fr;gap:16px;padding:22px 0}.strip{grid-template-columns:minmax(0,1fr) auto;gap:8px}
 .with-video{grid-template-columns:1fr;gap:8px}
 .model-title{grid-column:1/-1}.controls,.model-row,.segment-head,footer{padding:12px}.switches>small{margin-left:0}
 footer{grid-template-columns:1fr}.settings{align-items:flex-start}.views button{max-width:100%}nav button{font-size:12px}}
"""


JS = """
'use strict';
const pack = JSON.parse(document.querySelector('#pack-data').textContent);
const cards = Array.from(document.querySelectorAll('article'));
const models = Object.entries(pack.models);
const checks = Array.from(document.querySelectorAll('#checks input'));
const norm = document.querySelector('#norm');
const sync = document.querySelector('#sync');
const videoSync = document.querySelector('#video-sync');
const notice = document.querySelector('#notice');
const clips = new Map();
// Local-file media can be silenced when routed through a cross-origin Web Audio source.
const AudioEngine = window.AudioContext || window.webkitAudioContext;
const useWebAudio = Boolean(AudioEngine) && location.protocol !== 'file:';
let context = null;
let active = null;
let activeCard = cards[0];
let filter = '';

for (const [index, card] of cards.entries()) {
  const video = card.querySelector('video');
  for (const row of card.querySelectorAll('.model-row')) {
    clips.set(row.querySelector('audio'), {
      row, card, video, badge: row.querySelector('.gain'), node: null,
      db: pack.segments[index].clips[row.dataset.model].gain_db
    });
  }
}

function updateGain(clip) {
  const db = norm.checked ? (clip.db ?? 0) : 0;
  if (clip.node) clip.node.gain.value = 10 ** (db / 20);
  const label = (db >= 0 ? '+' : '') + db.toFixed(1) + ' dB';
  if (!norm.checked || !useWebAudio) clip.badge.textContent = '原电平';
  else if (clip.db === null) clip.badge.textContent = '缺少 RMS · 原电平';
  else if (clip.node && context.state === 'running') clip.badge.textContent = label;
  else clip.badge.textContent = '待应用 ' + label;
}

function connectActive() {
  if (!active || !norm.checked || !context || context.state !== 'running') return;
  const clip = clips.get(active);
  if (!clip.node && clip.db !== null) {
    try {
      const gain = context.createGain();
      gain.connect(context.destination);
      context.createMediaElementSource(active).connect(gain);
      clip.node = gain;
    } catch {
      notice.textContent = '当前浏览器无法启用归一化，将按原电平试听。';
    }
  }
  updateGain(clip);
}

function enableAudio() {
  if (!norm.checked && !context) return;
  if (!useWebAudio) {
    notice.textContent = '当前按原电平试听。请通过 HTTP 在支持 Web Audio 的浏览器中启用归一化。';
    return;
  }
  try {
    if (!context) {
      context = new AudioEngine();
      context.onstatechange = () => {
        connectActive();
        clips.forEach(updateGain);
      };
    }
    if (context.state === 'running') connectActive();
    else {
      // Keep native audio connected directly until resume succeeds.
      context.resume().then(connectActive).catch(() => {
        notice.textContent = '归一化等待启用，请再次点击播放控件。';
      });
    }
  } catch {
    notice.textContent = '音频处理未启用，当前按原电平试听。';
  }
}

function alignVideo(audio, video, tolerance = 0) {
  if (Math.abs(video.currentTime - audio.currentTime) > tolerance) video.currentTime = audio.currentTime;
}

function startVideo(audio) {
  const video = clips.get(audio).video;
  if (!video || !videoSync.checked) return;
  video.muted = true;
  video.playbackRate = audio.playbackRate;
  alignVideo(audio, video, video.paused ? 0 : 0.12);
  if (video.paused) video.play().catch(() => {});
}

function pauseVideo(clip) {
  if (videoSync?.checked) clip.video?.pause();
}

function focusCard(card) {
  const previous = clips.get(active);
  if (previous?.video && previous.card !== card && videoSync.checked) {
    active.pause();
    pauseVideo(previous);
  }
  activeCard = card;
}

let handoffSeek = null;
let editedAudio = null;
function selectAudio(audio) {
  const next = clips.get(audio);
  if (active !== audio) {
    handoffSeek = null;
    editedAudio = null;
    if (active) {
      const previous = clips.get(active);
      if (previous.card !== next.card) pauseVideo(previous);
      if (!active.paused && sync.checked && previous.card === next.card) {
        const position = active.currentTime;
        // Before loadedmetadata, currentTime sets the default playback start position.
        audio.currentTime = Number.isFinite(audio.duration) ? Math.min(position, audio.duration) : position;
        handoffSeek = audio;
      }
      active.pause();
      previous.row.classList.remove('current');
    }
    active = audio;
    next.row.classList.add('current');
  }
  activeCard = next.card;
  enableAudio();
}

function play(audio) {
  if (!audio) return;
  selectAudio(audio);
  audio.play().catch(error => {
    if (active === audio && audio.paused) pauseVideo(clips.get(audio));
    if (error.name !== 'AbortError') notice.textContent = '播放失败，请检查 FLAC 文件或使用原生播放控件重试。';
  });
}

for (const [audio, clip] of clips) {
  updateGain(clip);
  audio.addEventListener('play', () => {
    if (!audio.paused) {
      selectAudio(audio);
      startVideo(audio);
    }
  });
  if (clip.video) {
    audio.addEventListener('pause', () => {
      if (active === audio && audio.paused) pauseVideo(clip);
    });
    for (const event of ['seeking', 'seeked']) {
      audio.addEventListener(event, () => {
        if (!videoSync.checked) return;
        if (active && active !== audio && clips.get(active).card === clip.card && !active.paused) {
          // A scrub on another native control takes over. Ignore late events from the previous track.
          if (editedAudio !== audio) return;
          active.pause();
          pauseVideo(clip);
          selectAudio(audio);
        }
        alignVideo(audio, clip.video, handoffSeek === audio ? 0.12 : 0);
        if (event === 'seeked' && handoffSeek === audio) handoffSeek = null;
      });
    }
    audio.addEventListener('timeupdate', () => {
      if (active === audio && videoSync.checked && !audio.paused) alignVideo(audio, clip.video, 0.12);
    });
    audio.addEventListener('ratechange', () => {
      if (active === audio && videoSync.checked) clip.video.playbackRate = audio.playbackRate;
    });
    for (const event of ['focus', 'pointerdown']) {
      audio.addEventListener(event, () => { editedAudio = audio; });
    }
  }
  audio.addEventListener('pointerdown', enableAudio);
  audio.addEventListener('click', enableAudio);
  clip.row.querySelector('.listen').addEventListener('click', () => play(audio));
}
videoSync?.addEventListener('change', () => {
  if (!active) return;
  const video = clips.get(active).video;
  if (!video) return;
  if (!videoSync.checked || active.paused) video.pause();
  if (videoSync.checked) {
    if (active.paused) alignVideo(active, video);
    else startVideo(active);
  }
});
norm.addEventListener('change', () => {
  notice.textContent = '';
  if (norm.checked) enableAudio();
  clips.forEach(updateGain);
});

function applyView() {
  const visible = new Set(checks.filter(c => c.checked).map(c => c.value));
  for (const card of cards) card.hidden = !!filter && card.dataset.bucket !== filter;
  for (const [audio, clip] of clips) {
    clip.row.hidden = !visible.has(clip.row.dataset.model);
    if (audio === active && (clip.row.hidden || clip.card.hidden)) {
      audio.pause();
      pauseVideo(clip);
      clip.row.classList.remove('current');
      active = null;
    }
  }
  if (activeCard?.hidden) activeCard = cards.find(card => !card.hidden);
  for (const tab of document.querySelectorAll('[data-filter]')) {
    tab.setAttribute('aria-pressed', String(tab.dataset.filter === filter));
  }
  const isCore = models.every(([mid, model]) => visible.has(mid) === model.core);
  document.querySelector('#core').setAttribute('aria-pressed', String(isCore));
  document.querySelector('#all').setAttribute('aria-pressed', String(visible.size === models.length));
}

for (const tab of document.querySelectorAll('[data-filter]')) {
  tab.onclick = () => { filter = tab.dataset.filter; applyView(); };
}
for (const preset of ['core', 'all']) {
  document.getElementById(preset).onclick = () => {
    for (const check of checks) check.checked = preset === 'all' || pack.models[check.value].core;
    applyView();
  };
}
checks.forEach(check => check.onchange = applyView);
applyView();
for (const link of document.querySelectorAll('.jump a')) {
  link.onclick = () => {
    focusCard(document.getElementById(decodeURIComponent(link.hash.slice(1))));
    if (activeCard.hidden) { filter = activeCard.dataset.bucket; applyView(); }
    activeCard.scrollIntoView();
  };
}

const records = new Map();
for (const card of cards) {
  const sid = card.dataset.segment;
  const storageKey = JSON.stringify(['listening-pack-v1', pack.audio_id, sid]);
  const favorite = card.querySelector('select');
  const note = card.querySelector('textarea');
  const status = card.querySelector('.saved');
  try {
    const saved = JSON.parse(localStorage.getItem(storageKey)) || {};
    favorite.value = saved.favorite_model || '';
    note.value = typeof saved.note === 'string' ? saved.note : '';
  } catch {
    status.textContent = '未能读取本地记录，可导出本次听感。';
  }
  function record() { return {segment_id: sid, favorite_model: favorite.value || null, note: note.value}; }
  records.set(sid, record);
  function save() {
    try {
      localStorage.setItem(storageKey, JSON.stringify(record()));
      status.textContent = '已保存到此浏览器';
    } catch {
      status.textContent = '本地保存不可用，请导出听感记录。';
    }
  }
  note.oninput = save;
  favorite.onchange = save;
  card.addEventListener('pointerdown', () => focusCard(card));
  card.addEventListener('focusin', () => focusCard(card));
  card.querySelector('.reset').onclick = () => {
    for (const audio of card.querySelectorAll('audio')) { audio.pause(); audio.currentTime = 0; }
    const video = card.querySelector('video');
    if (video && videoSync.checked) { video.pause(); video.currentTime = 0; }
  };
}
document.querySelector('#export').onclick = () => {
  const data = {audio_id: pack.audio_id, records: Array.from(records.values(), read => read())};
  const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], {type: 'application/json'}));
  const link = document.createElement('a');
  link.href = url;
  link.download = pack.audio_id + '-listening-notes.json';
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
};

document.addEventListener('keydown', event => {
  if (event.repeat || event.altKey || event.ctrlKey || event.metaKey ||
      event.target.closest('input, select, textarea, [contenteditable=true]') || !activeCard) return;
  const visible = activeCard.querySelectorAll('.model-row:not([hidden]) audio');
  if (/^[1-9]$/.test(event.key) && visible[Number(event.key) - 1]) {
    event.preventDefault();
    play(visible[Number(event.key) - 1]);
  } else if (event.code === 'Space' && !event.target.closest('summary, video')) {
    event.preventDefault();
    const audio = active && clips.get(active).card === activeCard ? active : visible[0];
    if (audio && !audio.paused) audio.pause();
    else play(audio);
  }
});
"""


def build_listening_page(audio_id="live", outputs=OUTPUTS):
    if not audio_id or Path(audio_id).name != audio_id or audio_id == "..":
        raise ValueError("Expected an audio ID, not a path")
    data = load_pack(audio_id, outputs)
    html = render_page(data)
    page = outputs / "reports" / audio_id / "listening_pack" / "index.html"
    stream = NamedTemporaryFile(mode="w", dir=page.parent, encoding="utf-8", delete=False)
    tmp = Path(stream.name)
    try:
        with stream:
            stream.write(html)
        tmp.replace(page)
    finally:
        tmp.unlink(missing_ok=True)
    return page


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio-id", default="live")
    page = build_listening_page(parser.parse_args().audio_id)
    print(f"{page} ({page.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
