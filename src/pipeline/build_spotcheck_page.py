"""Build an offline-capable synced video+audio spotcheck workbench for routed pipeline results."""

import argparse
from collections import defaultdict
from html import escape
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote

from .quality_tags import TAG_META_ZH, TIER_META_ZH, classify_segment_quality, write_training_manifest


ROUTE_META = {
    "R0_CLEAN_PASSTHROUGH": ("R0 · 干净直通 48k + 软门控", "pass", "原生 48 kHz 直通，免去噪"),
    "R1_STANDARD_SE": ("R1 · 常规去噪 (TF-GridNet 48k + 门控)", "pass", "H1 判别式 48k 主力，快且保真"),
    "R2_HEAVY_BGM_FLOW": ("R2 · 重度原唱 (BSRNN-Flow 48k + 门控)", "pass", "H2 流匹配 48k N=15，强原唱专杀"),
    "R3_AV_OVERLAP": ("R3 · 多人同刻重叠 (AV-TSE 级联 + 门控)", "pass", "H3 TFGridNet→AV_MossFormer2_TSE→SR48k"),
    "R4_SINGING_VOCAL": ("R4 · 主播清唱提取 (Mel-RoFormer 48k + 门控)", "pass", "Mel-Band RoFormer big_beta6 去伴奏留纯清唱"),
    "R_DROP_NO_LIP": ("DROP · 无有效目标口型（自动剔除）", "filter", "闭嘴纯原唱 / 非目标连麦队友，输出归零"),
    "R_DROP_SINGING_OR_BGM": ("DROP · 纯BGM / 背景原唱（自动剔除）", "filter", "主播未唱的纯伴奏或背景原唱，输出归零"),
}
ROUTE_ORDER = tuple(ROUTE_META)


def h(val):
    return escape(str(val), quote=True)


def num(val, dec=2):
    return "—" if val is None else f"{val:.{dec}f}"


def chip(text, cls=""):
    return f'<span class="chip {cls}">{h(text)}</span>'


def build_spotcheck_page(run_dir: Path) -> Path:
    pack = run_dir / "spotcheck_pack"
    report = json.loads((run_dir / "pipeline_report.json").read_text(encoding="utf-8"))
    manifest = [json.loads(l) for l in (pack / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    qa = {}
    qa_path = run_dir / "quality_audit.jsonl"
    if qa_path.exists():
        for l in qa_path.read_text(encoding="utf-8").splitlines():
            if l.strip():
                row = json.loads(l)
                qa[row["segment_id"]] = row
    if (run_dir / "final_routed.jsonl").is_file():
        write_training_manifest(run_dir)

    # Calibration gains from pipeline report (so Raw and Routed Clean play at equal active-speech loudness -24 dBFS!)
    cal = report.get("calibration") or {}
    raw_gain = cal.get("raw", {}).get("gain_db", 0.0)
    cln_gain = cal.get("clean", {}).get("gain_db", 0.0)
    # Clamp to safe WebAudio bounds
    raw_gain = max(-12.0, min(24.0, float(raw_gain)))
    cln_gain = max(-12.0, min(24.0, float(cln_gain)))

    # Optional full-video compressed media + complete color-coded timeline
    full_videos = []
    fv_path = pack / "full_videos.json"
    if fv_path.is_file():
        for fv in json.loads(fv_path.read_text(encoding="utf-8")):
            for key, suf in (("video", ".mp4"), ("raw", ".m4a"), ("clean", ".m4a")):
                rel = Path(fv[key])
                fp = (root / rel).resolve()
                if rel.is_absolute() or ".." in rel.parts or rel.suffix.lower() != suf or not fp.is_relative_to(root) or not fp.is_file():
                    raise ValueError(f"Invalid full_video {key} path for {fv['video_id']}: {rel}")
            full_videos.append(fv)

    # Validate media files inside pack root
    root = pack.resolve()
    segments = []
    for row in manifest:
        for key, suf in (("video", ".mp4"), ("raw", ".flac"), ("routed_clean", ".flac")):
            rel = Path(row[key])
            fp = (root / rel).resolve()
            if rel.is_absolute() or ".." in rel.parts or rel.suffix.lower() != suf or not fp.is_relative_to(root) or not fp.is_file():
                raise ValueError(f"Invalid {key} path for {row['segment_id']}: {rel}")
        q = qa.get(row["segment_id"])
        is_drop = row["route"].startswith("R_DROP")
        verdict = classify_segment_quality(row, q)
        seg_raw_gain = max(-12.0, min(24.0, float(row.get("raw_gain_db", raw_gain))))
        seg_cln_gain = 0.0 if is_drop else max(-12.0, min(24.0, float(row.get("clean_gain_db", cln_gain))))
        segments.append({
            **row,
            "qa": q,
            "verdict": verdict,
            "raw_gain_db": seg_raw_gain,
            "clean_gain_db": seg_cln_gain,
        })

    # Order segments by tier (review first? No, clean -> review -> drop, or route order cleanly)
    tier_order = {"clean": 0, "review": 1, "drop": 2}
    order_idx = {r: i for i, r in enumerate(ROUTE_ORDER)}
    segments.sort(key=lambda s: (tier_order.get(s["verdict"]["training_tier"], 9), order_idx.get(s["route"], 99), s["segment_id"]))

    by_tier = defaultdict(list)
    by_route = defaultdict(list)
    by_video = defaultdict(list)
    for s in segments:
        by_tier[s["verdict"]["training_tier"]].append(s)
        by_route[s["route"]].append(s)
        by_video[s["video_id"]].append(s)

    tabs, jumps = [], []
    for tier_key in ("clean", "review", "drop"):
        grp = by_tier.get(tier_key)
        if grp:
            tabs.append(f'<button type="button" class="tier-tab {tier_key}" data-tier-filter="{tier_key}" aria-pressed="false">{h(TIER_META_ZH[tier_key])} ({len(grp)})</button>')
    for rt in ROUTE_ORDER:
        grp = by_route.get(rt)
        if not grp:
            continue
        title, cls, _ = ROUTE_META[rt]
        tabs.append(f'<button type="button" data-filter="{h(rt)}" aria-pressed="false">{h(rt.split("_")[0] if not rt.startswith("R_DROP") else rt)} ({len(grp)})</button>')
        links = " ".join(f'<a href="#seg-{h(s["segment_id"])}">{h(s["segment_id"])}</a>' for s in grp)
        jumps.append(f'<tr><th scope="row"><span class="chip {cls}">{h(title)}</span></th><td>{links}</td><td>{len(grp)}</td></tr>')
    video_tabs = []
    if len(by_video) > 1:
        for vid in sorted(by_video):
            video_tabs.append(f'<button type="button" data-video-filter="{h(vid)}" aria-pressed="false">{h(vid)} ({len(by_video[vid])})</button>')

    cards_html = []
    for s in segments:
        sid = h(s["segment_id"])
        rt = s["route"]
        rtitle, rcls, rdesc = ROUTE_META.get(rt, (rt, "", ""))
        q = s["qa"]
        v = s["verdict"]
        tier = v["training_tier"]
        is_drop = rt.startswith("R_DROP")
        reason_str = ("：" + " / ".join(v["hard_issues_zh"])) if v["hard_issues_zh"] else ""
        tier_badge = f'<span class="tier-badge {tier}">{h(v["tier_label_zh"] + reason_str)}</span>'

        flag_chips_list = []
        for f in (s.get("flags") or []):
            zh, sev = TAG_META_ZH.get(f, (f, "info"))
            cls_map = {"pass": "pass", "info": "info", "bad": "bad", "drop": "drop"}
            flag_chips_list.append(chip(zh, cls_map.get(sev, "info")))
        flag_chips = "".join(flag_chips_list)

        head_chips = " ".join([
            chip("🎤 清唱" if rt == "R4_SINGING_VOCAL" else ("🗣️ 说话" if not is_drop else "🔇 剔除"), "pass" if not is_drop else "drop"),
            chip(s["video_id"]),
            chip(f"唇动 {num(s['valid_seed_ratio'] * 100, 1)}%"),
            chip(f"门控开 {num(s['asd_gate_open_ratio'] * 100, 1)}%"),
            chip(f"视觉重叠 {num(s['visual_overlap_ratio'] * 100, 1)}%") if s.get("room_face_count", 1) >= 2 else "",
            chip(f"CED音乐 {num(s['ced_music'], 3)} / 语音 {num(s['ced_speech'], 3)}"),
            flag_chips,
        ])
        raw_chips = [chip("原始直播音频")]
        cln_chips = [chip(rtitle, rcls)]
        if q:
            qr, qc = q["raw"], q["clean"]
            raw_chips += [
                chip(f"CED乐器 {num(qr['ced_instrument'], 4)}" if rt == "R4_SINGING_VOCAL" else f"CED音乐 {num(qr['ced_music'], 3)}"),
                chip(f"PQ/PC {num(qr['ab_pq'])} / {num(qr['ab_pc'])}"),
                chip(f"闭嘴漏音 {num(qr['cal_non_lip_leak'], 3)}", "filter" if qr["cal_non_lip_leak"] > 0.1 else ""),
            ]
            cln_chips += [
                (chip(f"CED乐器 {num(qc['ced_instrument'], 4)} (Δ{num(qc['ced_instrument'] - qr['ced_instrument'], 4)})", "pass" if qc["ced_instrument"] < 0.015 else "bad")
                 if rt == "R4_SINGING_VOCAL" else
                 chip(f"CED音乐 {num(qc['ced_music'], 3)} (Δ{num(qc['ced_music'] - qr['ced_music'], 3)})", "pass" if qc["ced_music"] < 0.08 else "bad")),
                chip(f"PQ/PC {num(qc['ab_pq'])} / {num(qc['ab_pc'])}"),
                chip(f"闭嘴漏音 {num(qc['cal_non_lip_leak'], 3)}", "pass" if qc["cal_non_lip_leak"] < 0.05 else "bad"),
            ]
            asr_q = q.get("asr") or {}
            spk_q = q.get("speaker") or {}
            if asr_q:
                od = asr_q.get("onset_del_chars", 0)
                cln_chips.append(chip(
                    f"句首切字 {od} ({asr_q.get('onset_del_text', '')})" if od else "句首完整",
                    "bad" if od else "pass",
                ))
            if spk_q and spk_q.get("post_min_sim") is not None:
                sim = spk_q["post_min_sim"]
                cln_chips.append(chip(f"主播声纹 {num(sim, 3)}", "pass" if sim >= 0.35 else "bad"))
            if spk_q and spk_q.get("singing_verified_mode"):
                mode_zh = "核心清唱" if spk_q["singing_verified_mode"] == "core" else "同歌锚定"
                s_sim = spk_q.get("singing_anchor_sim")
                s_txt = f" · 唱锚 {num(s_sim, 2)}" if s_sim is not None else ""
                cln_chips.append(chip(f"清唱核验({mode_zh}){s_txt}", "pass"))
            if spk_q and spk_q.get("muted_islands"):
                cln_chips.append(chip(f"已切非主播岛 {spk_q['muted_islands']} 个", "pass"))
            if spk_q and spk_q.get("sub_muted_spans"):
                spans_s = ", ".join(f"{a:.1f}-{b:.1f}s" for a, b in spk_q["sub_muted_spans"])
                cln_chips.append(chip(f"已切重叠原唱 {spans_s}", "pass"))
            if spk_q and spk_q.get("omitted_target_islands"):
                om_s = ", ".join(f"{o['start_sec']:.1f}-{o['end_sec']:.1f}s" for o in spk_q["omitted_target_islands"])
                cln_chips.append(chip(f"疑似漏句 {om_s}", "bad"))
            for al in (q.get("alerts") or []):
                zh, sev = TAG_META_ZH.get(al, (al, "bad"))
                cln_chips.append(chip(zh, "bad" if sev == "bad" else "info"))
        else:
            cln_chips.append(chip("已自动剔除 · 整轨归零静音", "drop"))

        raw_chips.append('<span class="chip gain"></span>')
        cln_chips.append('<span class="chip gain"></span>')

        vid_src = h(quote(s["video"], safe="/"))
        raw_src = h(quote(s["raw"], safe="/"))
        cln_src = h(quote(s["routed_clean"], safe="/"))
        clean_text_html = ""
        if q and q.get("asr"):
            clean_text_html = f'<p class="raw-text"><span>清洗后 SenseVoice</span> {h(q["asr"].get("sv_clean_text") or "（空）")}</p>'

        cards_html.append(f"""
        <article id="seg-{sid}" data-segment="{sid}" data-route="{h(rt)}" data-tier="{tier}" data-video="{h(s['video_id'])}">
          <header class="segment-head with-video">
            <div>
              <div class="section-heading">
                <div>{tier_badge} <div class="bucket-title {rcls}">{h(rtitle)}</div><h2>{sid}</h2><p class="segment-note">{h(rdesc)}</p></div>
                <button class="reset" type="button">↺ 重置到 0s</button>
              </div>
              <div class="meta"><b>{num(s['start_sec'])} – {num(s['end_sec'])} s</b> <span>{num(s['duration_sec'])} 秒</span> {head_chips}</div>
              <p class="raw-text"><span>原始 SenseVoice</span> {h(s.get('sv_text') or '（空）')}</p>
              {clean_text_html}
            </div>
            <video muted playsinline preload="metadata" controls src="{vid_src}" aria-label="{sid} 同步口型视频"></video>
          </header>
          <div class="model-row" data-track="raw">
            <div class="strip">
              <div class="model-title"><b class="code">1 · RAW</b> <strong>原始直播音频</strong></div>
              <audio controls preload="metadata" src="{raw_src}" aria-label="{sid} 原始音频"></audio>
              <button type="button" class="listen">▶ 同刻切听</button>
            </div>
            <div class="chips">{''.join(raw_chips)}</div>
          </div>
          <div class="model-row" data-track="clean">
            <div class="strip">
              <div class="model-title"><b class="code">2 · CLEAN</b> <strong>{'路由丢弃（静音归零）' if is_drop else '分流清洗输出 (48 kHz)'}</strong></div>
              <audio controls preload="metadata" src="{cln_src}" aria-label="{sid} 清洗后音频"></audio>
              <button type="button" class="listen">▶ 同刻切听</button>
            </div>
            <div class="chips">{''.join(cln_chips)}</div>
          </div>
        </article>""")

    sec = report["seconds"]
    is_key_mode = report.get("mode") == "key_cases_low_vram_v2"
    n_gpus = len(report.get("physical_gpus") or [0, 1, 2, 3])
    gpu_zh = {4: "四卡", 8: "八卡"}.get(n_gpus, f"{n_gpus}卡")
    total_dur = float(report.get("duration_sec", 1893.312))
    steady_x = total_dur / max(1e-6, float(sec["steady_compute"]))
    cold_x = total_dur / max(1e-6, float(sec["through_stitch"]))
    total_segs = int(report.get("segments", 165))
    kept_segs = int(report.get("kept", 0))
    dropped_segs = total_segs - kept_segs
    drop_pct = 100.0 * dropped_segs / max(1, total_segs)
    n_vids = len(report.get("tracks") or {}) or 5
    vid_names = ", ".join(report.get("tracks") or ())
    qall = (report.get("quality") or {}).get("all")
    al_sum = report.get("alerts") or {}
    al_chip = f'<b class="rec">独立告警 {al_sum["alerted_segments"]}/{al_sum["total_checked"]} 段</b>' if al_sum else ""
    q_chips = (
        f'<b class="rec">漏音 {num(qall["raw"]["cal_non_lip_leak"]*100, 1)}% → {num(qall["clean"]["cal_non_lip_leak"]*100, 1)}%</b>'
        f'<b class="rec">CED音乐 {num(qall["raw"]["ced_music"], 3)} → {num(qall["clean"]["ced_music"], 3)}</b>'
        if qall else '<b class="rec">全部片段已被拦截归零</b>'
    )
    speed_chips = (
        f'<b class="rec">v2 关键用例验证 {total_segs} 段 ({num(sec.get("key_cases_wall", 0.0), 1)}s)</b>'
        if is_key_mode else
        f'<b class="rec">稳态 {num(sec["steady_compute"], 1)}s ({num(steady_x, 1)}× 实时)</b>'
        f'<b class="rec">含冷启动 {num(sec["through_stitch"], 1)}s ({num(cold_x, 1)}× 实时)</b>'
    )
    overview_totals = (
        f'基于 5 条完整直播精选 <b>{total_segs} 条关键回归与代表段</b>（含 4 条问题回归 + 3 条低声纹风险段 + 全 6 类路由）→ '
        f'v2（修复 A–F + CAM++ 声纹过滤）保留 <b>{kept_segs} 段</b>、拦截 <b>{dropped_segs} 段 ({num(drop_pct, 1)}%)</b>。'
        if is_key_mode else
        f'{n_vids} 条完整直播（{h(vid_names) or "all5"} · {total_segs} 段 / {num(total_dur / 60.0, 2)} 分钟）→ {n_gpus} 卡自动分流保留 <b>{kept_segs} 段</b>、'
        f'丢弃 <b>{dropped_segs} 段 ({num(drop_pct, 1)}%)</b>；下方精选 <b>{len(segments)} 段</b>（含异常告警段与各类路由代表）。'
    )
    fv_section_html = ""
    if full_videos:
        fv_btns = []
        tot_vid_mb = sum(fv.get("video_bytes", 0) for fv in full_videos) / 1e6
        tot_aud_mb = sum(fv.get("raw_bytes", 0) + fv.get("clean_bytes", 0) for fv in full_videos) / 1e6
        for idx, fv in enumerate(full_videos):
            segs_fv = fv["segments"]
            dur_fv = max(1e-6, float(fv["duration_sec"]))
            c_dur = sum(s["duration_sec"] for s in segs_fv if s["training_tier"] == "clean")
            r_cnt = sum(1 for s in segs_fv if s["training_tier"] == "review")
            mm, ss = divmod(int(round(dur_fv)), 60)
            warn_s = f" · ⚠️{r_cnt}" if r_cnt else ""
            fv_btns.append(
                f'<button type="button" class="fv-tab" data-fv-idx="{idx}" aria-pressed="{"true" if idx == 0 else "false"}">'
                f'{h(fv["video_id"])} ({mm:02d}:{ss:02d} · 🟢{c_dur / dur_fv * 100:.0f}%{warn_s})</button>'
            )
        fv_section_html = f"""
<section id="full-video-workbench" class="fv-panel">
  <div class="fv-head">
    <div>
      <h2>完整视频与全轨音画审查（{len(full_videos)} 条整片）</h2>
      <p class="segment-note">已高压缩封装全部完整视频（{tot_vid_mb:.1f} MB）与双轨完整音频（{tot_aud_mb:.1f} MB）；点击时间轴任意位置即可秒跳，按键 <kbd>1</kbd>/<kbd>2</kbd> 无缝切听原始与清洗全轨。</p>
    </div>
    <div class="fv-legend">
      <span class="leg"><i class="sw clean"></i>可训练（说话/清唱）</span>
      <span class="leg"><i class="sw review"></i>异常（建议过滤）</span>
      <span class="leg"><i class="sw drop"></i>全静音（已剔除）</span>
    </div>
  </div>
  <nav class="fv-tabs">{''.join(fv_btns)}</nav>
  <div class="fv-body">
    <div class="fv-video-col">
      <video id="fv-video" muted playsinline preload="metadata" controls></video>
      <div class="fv-meta-line" id="fv-vid-stats"></div>
    </div>
    <div class="fv-audio-col">
      <div class="fv-track-row" data-fv-track="raw">
        <div class="fv-strip">
          <div class="model-title"><b class="code">1 · RAW</b> <strong>原始完整音轨</strong></div>
          <audio id="fv-audio-raw" controls preload="metadata"></audio>
          <button type="button" class="listen" id="fv-btn-raw">▶ 同刻切听</button>
        </div>
      </div>
      <div class="fv-track-row current" data-fv-track="clean">
        <div class="fv-strip">
          <div class="model-title"><b class="code">2 · CLEAN</b> <strong>清洗后完整音轨</strong></div>
          <audio id="fv-audio-clean" controls preload="metadata"></audio>
          <button type="button" class="listen" id="fv-btn-clean">▶ 同刻切听</button>
        </div>
      </div>
      <div class="fv-nav-tools">
        <button type="button" id="fv-prev-review">⏮ 上一异常</button>
        <button type="button" id="fv-next-review">⏭ 下一异常</button>
        <button type="button" id="fv-next-clean">⏭ 下一可训练</button>
        <label style="margin-left:auto;font-size:12.5px;color:var(--muted)">倍速
          <select id="fv-rate"><option value="1" selected>1.0×</option><option value="1.25">1.25×</option><option value="1.5">1.5×</option><option value="2">2.0×</option></select>
        </label>
      </div>
      <div class="fv-hud" id="fv-hud">点击上方视频或下方彩色时间轴开始审查…</div>
    </div>
  </div>
  <div class="fv-tl-wrap">
    <div class="fv-tl-summary" id="fv-tl-summary"></div>
    <div class="fv-timeline" id="fv-timeline" role="slider" aria-label="完整视频三色分段标注时间轴" tabindex="0">
      <div class="fv-tl-bars" id="fv-tl-bars"></div>
      <div class="fv-playhead" id="fv-playhead"></div>
      <div class="fv-tooltip" id="fv-tooltip" hidden></div>
    </div>
    <div class="fv-ticks" id="fv-ticks"></div>
  </div>
</section>"""

    payload = json.dumps({
        "segments": [{"segment_id": s["segment_id"], "route": s["route"],
                      "raw_gain_db": s["raw_gain_db"], "clean_gain_db": s["clean_gain_db"]} for s in segments],
        "full_videos": full_videos,
    }, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")

    html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{n_vids} 视频{gpu_zh}分流清洗效果抽检工作台</title><style>{CSS}</style></head><body><main>
<header class="mast"><div class="crumb"><i class="signal" aria-hidden="true"><i></i><i></i><i></i><i></i><i></i></i>
  {gpu_zh}分流清洗 <span>/</span> {'23 条关键用例复核' if is_key_mode else f'{n_vids} 完整视频（{num(total_dur / 60.0, 2)} 分钟）审查工作台'}</div>
  <div class="stats">
    {speed_chips}
    {q_chips}
    {al_chip}
  </div>
</header>
<section class="overview">
  <div>
    <h1>分流清洗效果 · 完整音画与抽检工作台</h1>
    <p class="totals">{overview_totals}</p>
    <p class="hint">点击任意音频的 <b>▶ 同刻切听</b> 或按键盘 <kbd>1</kbd>（Raw）/ <kbd>2</kbd>（清洗后）可在同一毫秒无缝切换，视频自动同步口型。</p>
  </div>
  <div class="jump"><table><caption>按路由跳转（下方抽检段）</caption><thead><tr><th>路由</th><th>片段</th><th>数</th></tr></thead><tbody>{''.join(jumps)}</tbody></table></div>
</section>
{fv_section_html}
<section class="controls">
  <nav><button type="button" data-filter="" aria-pressed="true">全部 ({len(segments)})</button>{''.join(tabs)}</nav>
  {f'<nav class="video-nav"><small style="color:var(--muted)">按视频筛选：</small>' + ''.join(video_tabs) + '</nav>' if video_tabs else ''}
  <div class="switches">
    <label><input id="norm" type="checkbox" checked>按活跃语音等响度校准 <small>−24 dBFS（静音丢弃段不放大）</small></label>
    <label><input id="sync" type="checkbox" checked>Raw / Clean 同刻无缝切换</label>
    <label><input id="video-sync" type="checkbox" checked>联动视频口型对比</label>
    <small><kbd>Space</kbd> 播放/暂停　<kbd>1</kbd> Raw　<kbd>2</kbd> Clean</small>
  </div>
  <div id="notice" role="status"></div>
</section>
<div id="cards">{''.join(cards_html)}</div>
</main>
<script type="application/json" id="pack-data">{payload}</script>
<script>{JS}</script>
</body></html>
"""
    page = pack / "index.html"
    tmp_f = NamedTemporaryFile(mode="w", dir=pack, encoding="utf-8", delete=False)
    tmp = Path(tmp_f.name)
    try:
        with tmp_f:
            tmp_f.write(html)
        os.chmod(tmp, 0o644)
        tmp.replace(page)
    finally:
        tmp.unlink(missing_ok=True)
    return page


CSS = """
:root{color-scheme:dark;--bg:#101415;--panel:#191e20;--line:#354042;--text:#edf1ee;--muted:#a4b4af;
 --mint:#a5e5bf;--gold:#eac184;--mono:ui-monospace,SFMono-Regular,Consolas,monospace}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font:15px/1.55 system-ui,"PingFang SC","Microsoft YaHei",sans-serif}
main{width:min(1440px,100%);padding:0 clamp(14px,4vw,56px) 48px;margin:auto}
button{font:inherit;color:inherit;border:1px solid var(--line);border-radius:6px;background:#232b2c;cursor:pointer;padding:6px 12px}
button:hover,a:hover{color:var(--mint)}button[aria-pressed=true]{background:var(--mint);border-color:var(--mint);color:#15291d;font-weight:650}
h1,h2,p{margin:0}h1{font-size:clamp(28px,3vw,44px);line-height:1.2;letter-spacing:-.04em}
h2{font:650 clamp(20px,1.8vw,28px)/1.3 var(--mono)}
.mast,.crumb,.stats,.section-heading,.meta,.switches,.chips,nav{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.mast,.section-heading{justify-content:space-between}
.mast{padding:14px 0;border-bottom:1px solid var(--line)}.crumb{gap:12px;font-weight:650}.crumb span{color:#657770}
.signal{display:inline-flex;height:26px;width:30px;align-items:center;gap:2px;justify-content:center;background:var(--mint);border-radius:5px}
.signal i{width:2px;height:8px;background:#214a32}.signal i:nth-child(even){height:14px}.signal i:nth-child(3){height:18px}
.rec{font:600 12px/1.4 var(--mono);background:#233329;color:var(--mint);border:1px solid #415e49;padding:4px 8px;border-radius:4px}
.overview{display:grid;grid-template-columns:1fr minmax(440px,1.05fr);gap:24px;align-items:center;padding:24px 0}
.totals{margin:10px 0 8px;color:var(--muted)}.totals b{color:var(--text)}.hint{color:var(--muted);font-size:13.5px}
.jump{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:10px 14px}
table{border-collapse:collapse;width:100%;font-size:13px}caption{text-align:left;font-weight:700;margin-bottom:6px}
th,td{text-align:left;padding:5px 4px;border-top:1px solid var(--line)}thead th{font-size:11px;color:var(--muted);font-weight:500}
td:last-child,th:last-child{text-align:right}td a{font:12px var(--mono);color:var(--mint);display:inline-block;padding:2px 4px}
.controls,article{border:1px solid var(--line);border-radius:12px;background:var(--panel)}
.controls{padding:14px 18px;margin-bottom:20px}.controls nav{border-bottom:1px solid var(--line);padding-bottom:10px}.controls nav.video-nav{padding-top:10px}
nav button{font:12.5px/1.5 var(--mono)}.switches{padding-top:10px;gap:10px 16px;font-size:13px}
.switches>small{margin-left:auto;color:var(--muted)}kbd{font:12px var(--mono);padding:2px 5px;border:1px solid var(--line);border-radius:4px;background:#232b2c}
input[type=checkbox]{accent-color:var(--mint);width:16px;height:16px;margin:0}label:has(input){display:inline-flex;align-items:center;gap:7px;cursor:pointer}
#notice:not(:empty){color:var(--gold);margin-top:8px;font-size:13px}
article{overflow:hidden;margin-bottom:20px;scroll-margin:12px}[hidden]{display:none!important}
.segment-head{padding:16px 20px;background:#202829}
.with-video{display:grid;grid-template-columns:minmax(0,1fr) minmax(200px,30%);align-items:center;gap:16px}
.with-video video{width:100%;max-height:240px;object-fit:contain;background:#000;border-radius:6px}
.bucket-title{display:inline-block;background:#273a32;color:var(--mint);padding:2px 8px;border-radius:4px;font:12px/1.6 var(--mono);margin-bottom:4px}
.bucket-title.filter{background:#392f24;color:var(--gold)}.segment-note{color:var(--muted);font-size:13px;margin-top:2px}
.meta{margin:8px 0;font-size:13px}.meta b,.code,.chip{font-family:var(--mono)}.raw-text{margin-top:6px;font-size:14px}.raw-text span{font:12px var(--mono);color:var(--muted);margin-right:6px}
.model-row{padding:12px 20px;border-top:1px solid var(--line);border-left:3px solid transparent}
.model-row.current{border-left-color:var(--mint);background:#1c2824}
.strip{display:grid;align-items:center;grid-template-columns:minmax(220px,.8fr) minmax(240px,1.2fr) auto;gap:12px}
.code{color:var(--mint);margin-right:6px}audio{width:100%;height:36px}.listen{color:var(--mint);font-size:13px;border-color:#486152}
.chips{gap:5px;margin-top:8px}.chip{padding:2px 7px;background:#242d2e;border-radius:4px;font-size:11.5px;color:#c4d0cb}
.chip.pass,.chip.gain{color:var(--mint);background:#1f3829;border:1px solid #325943}
.chip.info{color:#aebbb6;background:#242c2e;border:1px solid #354144}
.chip.filter{color:var(--gold);background:#392f24}
.chip.bad{color:#ff9e9e;background:#442023;border:1px solid #7a353b;font-weight:600}
.chip.drop{color:#d3a6a6;background:#2d2224;border:1px solid #52383c}
.tier-badge{display:inline-block;padding:3px 10px;border-radius:5px;font:700 12.5px/1.5 system-ui,"PingFang SC",sans-serif;margin:0 6px 6px 0}
.tier-badge.clean{background:#1d422d;color:#9cf2bc;border:1px solid #3c7d56}
.tier-badge.review{background:#522226;color:#ffb0b0;border:1px solid #a6444c}
.tier-badge.drop{background:#2d2729;color:#c7b2b5;border:1px solid #544346}
article[data-tier="review"]{border-color:#7a353b}
article[data-tier="clean"]{border-color:#355945}
.fv-panel{border:1px solid #3c544b;border-radius:12px;background:var(--panel);padding:18px 20px;margin-bottom:22px}
.fv-head{display:flex;justify-content:space-between;align-items:flex-start;gap:16px;flex-wrap:wrap;margin-bottom:12px}
.fv-legend{display:flex;gap:14px;flex-wrap:wrap;align-items:center;font-size:13px;background:#14191b;padding:8px 12px;border-radius:8px;border:1px solid var(--line)}
.leg{display:inline-flex;align-items:center;gap:6px}.sw{display:inline-block;width:14px;height:14px;border-radius:3px}
.sw.clean{background:#22c55e}.sw.review{background:#f59e0b}
.sw.drop{background:repeating-linear-gradient(-45deg,#333d42,#333d42 4px,#252d31 4px,#252d31 8px);border:1px solid #4d5a60}
.fv-tabs{display:flex;gap:8px;flex-wrap:wrap;padding-bottom:12px;border-bottom:1px solid var(--line);margin-bottom:14px}
.fv-tab{font:12.5px/1.5 var(--mono)}
.fv-body{display:grid;grid-template-columns:minmax(260px,380px) minmax(0,1fr);gap:18px;align-items:start}
.fv-video-col video{width:100%;max-height:360px;object-fit:contain;background:#000;border-radius:8px;display:block}
.fv-meta-line{margin-top:6px;font:12px/1.5 var(--mono);color:var(--muted)}
.fv-track-row{padding:10px 14px;border:1px solid var(--line);border-left:3px solid transparent;border-radius:8px;background:#161c1e;margin-bottom:10px}
.fv-track-row.current{border-left-color:var(--mint);background:#1b2823}
.fv-strip{display:grid;align-items:center;grid-template-columns:minmax(150px,.55fr) minmax(180px,1.2fr) auto;gap:10px}
.fv-nav-tools{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin:10px 0}
.fv-nav-tools button{font-size:12.5px;padding:5px 10px}
.fv-nav-tools select{background:#232b2c;color:var(--text);border:1px solid var(--line);border-radius:5px;padding:4px 8px;font:12.5px var(--mono)}
.fv-hud{padding:12px 14px;border-radius:8px;background:#141a1c;border:1px solid var(--line);font-size:13.5px;min-height:84px}
.fv-hud .hud-top{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-bottom:6px}
.fv-hud .hud-txt{color:#d7e0dc;margin-top:4px;font-size:13px}.fv-hud .hud-txt span{color:var(--muted);font:12px var(--mono);margin-right:6px}
.fv-tl-wrap{margin-top:14px;padding-top:12px;border-top:1px solid var(--line)}
.fv-tl-summary{display:flex;gap:14px;flex-wrap:wrap;font:12.5px/1.5 var(--mono);color:var(--muted);margin-bottom:6px}
.fv-tl-summary b{color:var(--text)}
.fv-timeline{position:relative;height:34px;border-radius:7px;background:#1e2629;border:1px solid #3c4a4e;cursor:pointer;user-select:none}
.fv-tl-bars{position:absolute;inset:0;display:flex;overflow:hidden;border-radius:6px}
.fv-seg{height:100%;box-sizing:border-box;border-right:1px solid rgba(16,20,21,.45);transition:filter .1s}
.fv-seg:hover{filter:brightness(1.25)}
.fv-seg.clean{background:#22c55e}.fv-seg.clean.singing{background:#14b8a6}
.fv-seg.review{background:#f59e0b}
.fv-seg.drop{background:repeating-linear-gradient(-45deg,#333d42,#333d42 4px,#242c30 4px,#242c30 8px)}
.fv-playhead{position:absolute;top:-4px;bottom:-4px;width:2px;background:#fff;box-shadow:0 0 6px #fff;pointer-events:none;left:0%}
.fv-tooltip{position:absolute;bottom:42px;transform:translateX(-50%);background:#0c1012;border:1px solid #4e635d;border-radius:7px;padding:7px 10px;font-size:12px;line-height:1.45;white-space:nowrap;max-width:440px;overflow:hidden;text-overflow:ellipsis;pointer-events:none;z-index:20;box-shadow:0 6px 20px rgba(0,0,0,.55)}
.fv-ticks{position:relative;height:18px;margin-top:4px;font:11px var(--mono);color:var(--muted)}
.fv-ticks span{position:absolute;transform:translateX(-50%)}
.fv-ticks span:first-child{transform:none}.fv-ticks span:last-child{transform:translateX(-100%)}
@media(max-width:860px){.overview,.with-video,.fv-body{grid-template-columns:1fr}.strip,.fv-strip{grid-template-columns:1fr auto}.model-title{grid-column:1/-1}}
"""

JS = """
'use strict';
const pack = JSON.parse(document.querySelector('#pack-data').textContent);
const cards = Array.from(document.querySelectorAll('article'));
const norm = document.querySelector('#norm');
const sync = document.querySelector('#sync');
const videoSync = document.querySelector('#video-sync');
const notice = document.querySelector('#notice');
const clips = new Map();
const AudioEngine = window.AudioContext || window.webkitAudioContext;
const useWebAudio = Boolean(AudioEngine) && location.protocol !== 'file:';
let context = null, active = null, activeCard = cards[0], filter = '', handoff = null, lastFocusMode = 'card';
let pauseFullPlayer = () => {};

for (const [idx, card] of cards.entries()) {
  const video = card.querySelector('video');
  const meta = pack.segments[idx];
  for (const row of card.querySelectorAll('.model-row')) {
    const db = row.dataset.track === 'raw' ? meta.raw_gain_db : meta.clean_gain_db;
    clips.set(row.querySelector('audio'), {row, card, video, badge: row.querySelector('.gain'), node: null, db});
  }
}

function updateGain(clip) {
  const db = norm.checked ? clip.db : 0;
  if (clip.node) clip.node.gain.value = 10 ** (db / 20);
  const label = (db >= 0 ? '+' : '') + db.toFixed(1) + ' dB';
  if (!norm.checked || !useWebAudio) clip.badge.textContent = '原电平';
  else if (clip.node && context.state === 'running') clip.badge.textContent = '校准 ' + label;
  else clip.badge.textContent = '待校准 ' + label;
}

function connectActive() {
  if (!active || !norm.checked || !context || context.state !== 'running') return;
  const clip = clips.get(active);
  if (!clip.node) {
    try {
      const gain = context.createGain();
      gain.connect(context.destination);
      context.createMediaElementSource(active).connect(gain);
      clip.node = gain;
    } catch { notice.textContent = '当前浏览器无法启用增益校准，按原电平播放。'; }
  }
  updateGain(clip);
}

function enableAudio() {
  if (!norm.checked && !context) return;
  if (!useWebAudio) { notice.textContent = 'file:// 直开按原电平试听；运行 python3 serve_local.py 可启用等响度校准。'; return; }
  if (!context) {
    context = new AudioEngine();
    context.onstatechange = () => { connectActive(); clips.forEach(updateGain); };
  }
  if (context.state === 'running') connectActive();
  else context.resume().then(connectActive).catch(() => {});
}

function alignVideo(audio, video, tol = 0) {
  if (video && Math.abs(video.currentTime - audio.currentTime) > tol) video.currentTime = audio.currentTime;
}
function startVideo(audio) {
  const v = clips.get(audio).video;
  if (!v || !videoSync.checked) return;
  v.muted = true;
  v.playbackRate = audio.playbackRate;
  alignVideo(audio, v, v.paused ? 0 : 0.12);
  if (v.paused) v.play().catch(() => {});
}
function pauseVideo(clip) { if (videoSync.checked) clip.video?.pause(); }

function selectAudio(audio) {
  const next = clips.get(audio);
  if (active !== audio) {
    if (active) {
      const prev = clips.get(active);
      if (!active.paused && sync.checked && prev.card === next.card) {
        const pos = active.currentTime;
        active.pause();
        handoff = audio;
        audio.currentTime = Number.isFinite(audio.duration) ? Math.min(pos, audio.duration) : pos;
      } else {
        active.pause();
        if (prev.card !== next.card) pauseVideo(prev);
      }
      prev.row.classList.remove('current');
    }
    active = audio;
    next.row.classList.add('current');
  }
  activeCard = next.card;
  enableAudio();
}

function play(audio) {
  if (!audio) return;
  pauseFullPlayer();
  lastFocusMode = 'card';
  selectAudio(audio);
  audio.play().catch(err => { if (err.name !== 'AbortError') notice.textContent = '播放失败，请重试。'; });
}

for (const [audio, clip] of clips) {
  updateGain(clip);
  audio.addEventListener('play', () => { if (!audio.paused) { selectAudio(audio); startVideo(audio); } });
  audio.addEventListener('pause', () => { if (active === audio && audio.paused) pauseVideo(clip); });
  for (const ev of ['seeking', 'seeked']) {
    audio.addEventListener(ev, () => {
      if (!videoSync.checked) return;
      alignVideo(audio, clip.video, handoff === audio ? 0.12 : 0);
      if (ev === 'seeked' && handoff === audio) handoff = null;
    });
  }
  audio.addEventListener('timeupdate', () => { if (active === audio && videoSync.checked && !audio.paused) alignVideo(audio, clip.video, 0.12); });
  audio.addEventListener('pointerdown', enableAudio);
  clip.row.querySelector('.listen').addEventListener('click', () => play(audio));
}
norm.addEventListener('change', () => { notice.textContent = ''; if (norm.checked) enableAudio(); clips.forEach(updateGain); });
videoSync.addEventListener('change', () => {
  if (!active) return;
  const v = clips.get(active).video;
  if (!v) return;
  if (!videoSync.checked || active.paused) v.pause();
  else startVideo(active);
});

const filterBtns = Array.from(document.querySelectorAll('[data-filter],[data-tier-filter],[data-video-filter]'));
function applyFilter(mode, val) {
  for (const c of cards) {
    if (!val) c.hidden = false;
    else if (mode === 'tier') c.hidden = c.dataset.tier !== val;
    else if (mode === 'video') c.hidden = c.dataset.video !== val;
    else c.hidden = c.dataset.route !== val;
  }
  if (active && clips.get(active).card.hidden) { active.pause(); pauseVideo(clips.get(active)); active = null; }
  if (activeCard?.hidden) activeCard = cards.find(c => !c.hidden);
  for (const t of filterBtns) {
    const match = mode === 'tier' ? t.dataset.tierFilter === val
      : (mode === 'video' ? t.dataset.videoFilter === val
      : (t.dataset.filter !== undefined && t.dataset.filter === val));
    t.setAttribute('aria-pressed', String(match));
  }
}
for (const tab of filterBtns) {
  tab.onclick = () => {
    if (tab.dataset.tierFilter !== undefined) applyFilter('tier', tab.dataset.tierFilter);
    else if (tab.dataset.videoFilter !== undefined) applyFilter('video', tab.dataset.videoFilter);
    else applyFilter('route', tab.dataset.filter);
  };
}
for (const card of cards) {
  card.addEventListener('pointerdown', () => { activeCard = card; });
  card.querySelector('.reset').onclick = () => {
    for (const a of card.querySelectorAll('audio')) { a.pause(); a.currentTime = 0; }
    const v = card.querySelector('video');
    if (v && videoSync.checked) { v.pause(); v.currentTime = 0; }
  };
}
document.addEventListener('keydown', e => {
  if (e.repeat || e.altKey || e.ctrlKey || e.metaKey || e.target.closest('input,button,select,video')) return;
  if (lastFocusMode === 'full' && window._fvKeyHandler) {
    if (window._fvKeyHandler(e)) return;
  }
  if (!activeCard) return;
  const audios = activeCard.querySelectorAll('audio');
  if ((e.key === '1' || e.key === '2') && audios[Number(e.key) - 1]) { e.preventDefault(); play(audios[Number(e.key) - 1]); }
  else if (e.code === 'Space') {
    e.preventDefault();
    const a = active && clips.get(active).card === activeCard ? active : audios[0];
    if (a && !a.paused) a.pause(); else play(a);
  }
});

// Full-video compressed player + 3-color interactive timeline
(function initFullVideo() {
  const fvs = pack.full_videos || [];
  const panel = document.querySelector('#full-video-workbench');
  if (!fvs.length || !panel) return;
  const fvVideo = document.querySelector('#fv-video');
  const fvRaw = document.querySelector('#fv-audio-raw');
  const fvClean = document.querySelector('#fv-audio-clean');
  const rowRaw = panel.querySelector('[data-fv-track="raw"]');
  const rowClean = panel.querySelector('[data-fv-track="clean"]');
  const btnRaw = document.querySelector('#fv-btn-raw');
  const btnClean = document.querySelector('#fv-btn-clean');
  const rateSel = document.querySelector('#fv-rate');
  const tl = document.querySelector('#fv-timeline');
  const tlBars = document.querySelector('#fv-tl-bars');
  const tlSummary = document.querySelector('#fv-tl-summary');
  const tlTicks = document.querySelector('#fv-ticks');
  const playhead = document.querySelector('#fv-playhead');
  const tooltip = document.querySelector('#fv-tooltip');
  const hud = document.querySelector('#fv-hud');
  const vidStats = document.querySelector('#fv-vid-stats');
  const fvTabs = Array.from(panel.querySelectorAll('.fv-tab'));

  let curIdx = 0;
  let fvActive = fvClean;
  let curSegId = null;

  function fmtTime(sec) {
    const s = Math.max(0, Math.floor(sec));
    const m = Math.floor(s / 60);
    return String(m).padStart(2, '0') + ':' + String(s % 60).padStart(2, '0');
  }
  function escHtml(str) {
    return String(str || '').replace(/[&<>"']/g, m => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m]));
  }
  function findSeg(fv, t) {
    const segs = fv.segments;
    for (let i = 0; i < segs.length; i++) {
      if (t >= segs[i].start_sec && t < segs[i].end_sec) return segs[i];
    }
    return segs[segs.length - 1] || null;
  }
  function pauseCardAudio() {
    if (active && !active.paused) {
      active.pause();
      pauseVideo(clips.get(active));
    }
  }
  pauseFullPlayer = () => {
    fvRaw.pause();
    fvClean.pause();
    fvVideo.pause();
  };

  function renderHud(seg, t) {
    if (!seg) return;
    if (seg.segment_id === curSegId && !t) return;
    curSegId = seg.segment_id;
    const tierName = seg.training_tier === 'clean'
      ? (seg.content_type === 'singing' ? '🟢 可训练 · 清唱' : '🟢 可训练 · 说话')
      : (seg.training_tier === 'review' ? '🟡 异常 · 建议过滤' : '⚫ 全静音 · 已剔除');
    const reasons = (seg.hard_issues_zh || []).length ? '（' + seg.hard_issues_zh.join(' / ') + '）' : '';
    const notes = (seg.info_notes_zh || []).map(x => '<span class="chip info">' + escHtml(x) + '</span>').join(' ');
    const rtChip = '<span class="chip">' + escHtml(seg.route) + '</span>';
    const rawTxt = seg.sv_raw_text ? '<div class="hud-txt"><span>原始 ASR</span>' + escHtml(seg.sv_raw_text) + '</div>' : '';
    const clnTxt = seg.training_tier !== 'drop'
      ? '<div class="hud-txt"><span>清洗 ASR</span>' + escHtml(seg.sv_clean_text || '（空）') + '</div>'
      : '<div class="hud-txt"><span>清洗输出</span>全静音归零</div>';
    hud.innerHTML =
      '<div class="hud-top">' +
        '<span class="tier-badge ' + escHtml(seg.training_tier) + '">' + escHtml(tierName + reasons) + '</span>' +
        '<b>' + escHtml(seg.segment_id) + '</b>' +
        '<span class="chip">' + seg.start_sec.toFixed(2) + ' – ' + seg.end_sec.toFixed(2) + ' s (' + seg.duration_sec.toFixed(1) + 's)</span>' +
        rtChip + notes +
      '</div>' + rawTxt + clnTxt;
  }

  function updatePlayhead(t) {
    const fv = fvs[curIdx];
    const pct = Math.max(0, Math.min(100, (t / Math.max(1e-6, fv.duration_sec)) * 100));
    playhead.style.left = pct.toFixed(3) + '%';
    const seg = findSeg(fv, t);
    if (seg && seg.segment_id !== curSegId) renderHud(seg, true);
  }

  function setActiveTrack(aud, shouldPlay) {
    const other = aud === fvRaw ? fvClean : fvRaw;
    const pos = !other.paused ? other.currentTime : (fvActive ? fvActive.currentTime : fvVideo.currentTime);
    other.pause();
    fvActive = aud;
    rowRaw.classList.toggle('current', aud === fvRaw);
    rowClean.classList.toggle('current', aud === fvClean);
    aud.playbackRate = Number(rateSel.value);
    fvVideo.playbackRate = Number(rateSel.value);
    if (Number.isFinite(pos) && Math.abs(aud.currentTime - pos) > 0.05) {
      aud.currentTime = Number.isFinite(aud.duration) ? Math.min(pos, aud.duration) : pos;
    }
    if (shouldPlay) {
      pauseCardAudio();
      lastFocusMode = 'full';
      fvVideo.currentTime = aud.currentTime;
      aud.play().catch(() => {});
      fvVideo.play().catch(() => {});
    }
  }

  function seekFull(t, autoPlay = false) {
    const fv = fvs[curIdx];
    const clamped = Math.max(0, Math.min(fv.duration_sec - 0.05, t));
    fvVideo.currentTime = clamped;
    fvRaw.currentTime = clamped;
    fvClean.currentTime = clamped;
    updatePlayhead(clamped);
    const seg = findSeg(fv, clamped);
    if (seg) renderHud(seg, true);
    if (autoPlay) setActiveTrack(fvActive, true);
  }

  function loadVideo(idx) {
    pauseFullPlayer();
    curIdx = idx;
    curSegId = null;
    const fv = fvs[idx];
    for (const b of fvTabs) b.setAttribute('aria-pressed', String(Number(b.dataset.fvIdx) === idx));
    fvVideo.src = fv.video;
    fvRaw.src = fv.raw;
    fvClean.src = fv.clean;
    fvVideo.load(); fvRaw.load(); fvClean.load();
    fvActive = fvClean;
    rowRaw.classList.remove('current');
    rowClean.classList.add('current');

    const cDur = fv.segments.filter(s => s.training_tier === 'clean').reduce((a, b) => a + b.duration_sec, 0);
    const rDur = fv.segments.filter(s => s.training_tier === 'review').reduce((a, b) => a + b.duration_sec, 0);
    const dDur = fv.segments.filter(s => s.training_tier === 'drop').reduce((a, b) => a + b.duration_sec, 0);
    const cCnt = fv.segments.filter(s => s.training_tier === 'clean').length;
    const rCnt = fv.segments.filter(s => s.training_tier === 'review').length;
    const dCnt = fv.segments.filter(s => s.training_tier === 'drop').length;
    const tot = Math.max(1e-6, fv.duration_sec);
    vidStats.textContent = fv.video_id + ' · ' + fv.width + '×' + fv.height + ' · ' + fmtTime(fv.duration_sec) +
      ' · 视频 ' + (fv.video_bytes / 1e6).toFixed(1) + ' MB · 全轨音频 ' + ((fv.raw_bytes + fv.clean_bytes) / 1e6).toFixed(1) + ' MB';
    tlSummary.innerHTML =
      '<span>🟢 可训练 <b>' + cCnt + '段 / ' + cDur.toFixed(1) + 's (' + (cDur/tot*100).toFixed(1) + '%)</b></span>' +
      '<span>🟡 异常 <b>' + rCnt + '段 / ' + rDur.toFixed(1) + 's (' + (rDur/tot*100).toFixed(1) + '%)</b></span>' +
      '<span>⚫ 全静音 <b>' + dCnt + '段 / ' + dDur.toFixed(1) + 's (' + (dDur/tot*100).toFixed(1) + '%)</b></span>';

    tlBars.innerHTML = fv.segments.map(s => {
      const w = (s.duration_sec / tot * 100).toFixed(4);
      const cls = 'fv-seg ' + s.training_tier + (s.content_type === 'singing' ? ' singing' : '');
      return '<div class="' + cls + '" style="width:' + w + '%"></div>';
    }).join('');

    const step = fv.duration_sec > 600 ? 120 : (fv.duration_sec > 180 ? 60 : (fv.duration_sec > 60 ? 20 : 5));
    const ticks = [];
    for (let t = 0; t <= fv.duration_sec; t += step) {
      ticks.push('<span style="left:' + (t / tot * 100).toFixed(2) + '%">' + fmtTime(t) + '</span>');
    }
    if (fv.duration_sec - Math.floor(fv.duration_sec / step) * step > step * 0.35) {
      ticks.push('<span style="left:100%">' + fmtTime(fv.duration_sec) + '</span>');
    }
    tlTicks.innerHTML = ticks.join('');
    playhead.style.left = '0%';
    renderHud(fv.segments[0], true);
  }

  for (const b of fvTabs) b.onclick = () => { lastFocusMode = 'full'; loadVideo(Number(b.dataset.fvIdx)); };
  btnRaw.onclick = () => setActiveTrack(fvRaw, true);
  btnClean.onclick = () => setActiveTrack(fvClean, true);
  rateSel.onchange = () => {
    const r = Number(rateSel.value);
    fvRaw.playbackRate = fvClean.playbackRate = fvVideo.playbackRate = r;
  };

  for (const aud of [fvRaw, fvClean]) {
    aud.addEventListener('play', () => {
      pauseCardAudio();
      lastFocusMode = 'full';
      const other = aud === fvRaw ? fvClean : fvRaw;
      other.pause();
      fvActive = aud;
      rowRaw.classList.toggle('current', aud === fvRaw);
      rowClean.classList.toggle('current', aud === fvClean);
      fvVideo.playbackRate = aud.playbackRate;
      if (Math.abs(fvVideo.currentTime - aud.currentTime) > 0.12) fvVideo.currentTime = aud.currentTime;
      if (fvVideo.paused) fvVideo.play().catch(() => {});
    });
    aud.addEventListener('pause', () => {
      if (fvActive === aud && aud.paused) fvVideo.pause();
    });
    aud.addEventListener('timeupdate', () => {
      if (fvActive !== aud) return;
      updatePlayhead(aud.currentTime);
      if (!aud.paused && Math.abs(fvVideo.currentTime - aud.currentTime) > 0.15) fvVideo.currentTime = aud.currentTime;
    });
    aud.addEventListener('seeked', () => {
      if (fvActive === aud) {
        fvVideo.currentTime = aud.currentTime;
        updatePlayhead(aud.currentTime);
      }
    });
  }
  fvVideo.addEventListener('seeked', () => {
    if (fvActive && Math.abs(fvActive.currentTime - fvVideo.currentTime) > 0.2) {
      fvActive.currentTime = fvVideo.currentTime;
      updatePlayhead(fvVideo.currentTime);
    }
  });
  fvVideo.addEventListener('play', () => {
    if (fvActive && fvActive.paused) {
      pauseCardAudio();
      lastFocusMode = 'full';
      fvActive.currentTime = fvVideo.currentTime;
      fvActive.play().catch(() => {});
    }
  });
  fvVideo.addEventListener('pause', () => {
    if (fvActive && !fvActive.paused) fvActive.pause();
  });

  tl.addEventListener('mousemove', e => {
    const fv = fvs[curIdx];
    const rect = tl.getBoundingClientRect();
    const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const t = ratio * fv.duration_sec;
    const seg = findSeg(fv, t);
    if (!seg) return;
    const tag = seg.training_tier === 'clean' ? (seg.content_type === 'singing' ? '🟢可训练(清唱)' : '🟢可训练(说话)')
      : (seg.training_tier === 'review' ? '🟡异常' : '⚫全静音');
    const txt = (seg.sv_clean_text || seg.sv_raw_text || '').slice(0, 26);
    tooltip.textContent = fmtTime(t) + ' · ' + seg.segment_id + ' · ' + tag + ' · ' + seg.route + (txt ? ' · ' + txt : '');
    tooltip.style.left = Math.max(12, Math.min(88, ratio * 100)) + '%';
    tooltip.hidden = false;
  });
  tl.addEventListener('mouseleave', () => { tooltip.hidden = true; });
  tl.addEventListener('click', e => {
    const fv = fvs[curIdx];
    const rect = tl.getBoundingClientRect();
    const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    lastFocusMode = 'full';
    seekFull(ratio * fv.duration_sec, true);
  });

  function jumpTier(tier, dir) {
    const fv = fvs[curIdx];
    const list = fv.segments.filter(s => s.training_tier === tier);
    if (!list.length) { notice.textContent = fv.video_id + ' 中没有「' + (tier === 'review' ? '异常' : '可训练') + '」片段。'; return; }
    notice.textContent = '';
    const now = fvActive ? fvActive.currentTime : 0;
    let target = null;
    if (dir > 0) target = list.find(s => s.start_sec > now + 0.15) || list[0];
    else target = [...list].reverse().find(s => s.start_sec < now - 0.5) || list[list.length - 1];
    lastFocusMode = 'full';
    seekFull(target.start_sec, true);
  }
  document.querySelector('#fv-prev-review').onclick = () => jumpTier('review', -1);
  document.querySelector('#fv-next-review').onclick = () => jumpTier('review', 1);
  document.querySelector('#fv-next-clean').onclick = () => jumpTier('clean', 1);

  window._fvKeyHandler = e => {
    if (e.key === '1') { e.preventDefault(); setActiveTrack(fvRaw, true); return true; }
    if (e.key === '2') { e.preventDefault(); setActiveTrack(fvClean, true); return true; }
    if (e.code === 'Space') {
      e.preventDefault();
      if (fvActive && !fvActive.paused) pauseFullPlayer();
      else setActiveTrack(fvActive || fvClean, true);
      return true;
    }
    return false;
  };
  panel.addEventListener('pointerdown', () => { lastFocusMode = 'full'; });
  loadVideo(0);
})();
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path(__file__).resolve().parents[2] / "outputs/pipeline/all5")
    page = build_spotcheck_page(parser.parse_args().run_dir)
    print(f"Built {page} ({page.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
