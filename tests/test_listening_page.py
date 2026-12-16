"""End-to-end acceptance tests for the live listening pack, using only stdlib."""

from html.parser import HTMLParser
from http.client import HTTPConnection, HTTPResponse
from io import BytesIO
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
from urllib.parse import quote, urlsplit

from scripts.serve_listening_pack import PackHandler
from src.eval.build_listening_page import LABELS, build_listening_page, render_page


ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / "outputs/reports/live/listening_pack"
EVAL = ROOT / "outputs/eval/live"
MODELS = ["raw", "tfgridnet_urgent25", "zipenhancer_16k", "mossformer2_se_48k",
          "mel_roformer_big_beta6", "uvr_mdx_inst_hq3", "bs_roformer_sw", "bs_mamba2",
          "anyenhance_v1_45m", "cascade_mel_roformer_mossformer48k",
          "cascade_bs_roformer_sw_mossformer48k"]


def strict_json(raw):
    def reject(token):
        raise ValueError(token)
    return json.loads(raw, parse_constant=reject)


class PageParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.segments = []
        self.players = []
        self.videos = []
        self.resources = []
        self.payload = ""
        self.in_payload = False

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "article":
            self.segments.append(attrs["data-segment"])
        if tag == "audio":
            self.players.append(attrs)
        if tag == "video":
            self.videos.append(attrs)
        if tag == "script":
            self.in_payload = attrs.get("type") == "application/json"
        for attr in ("src", "href"):
            if attr in attrs:
                self.resources.append(attrs[attr])

    def handle_endtag(self, tag):
        if tag == "script":
            self.in_payload = False

    def handle_data(self, data):
        if self.in_payload:
            self.payload += data


class ListeningPackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.page = build_listening_page()
        cls.parser = PageParser()
        cls.parser.feed(cls.page.read_text(encoding="utf-8"))
        cls.parser.close()
        cls.payload = strict_json(cls.parser.payload)
        cls.manifest = [json.loads(line) for line in (PACK / "manifest.jsonl").read_text().splitlines()]
        cls.sample = cls.manifest[0]["clips"]["raw"]["path"]
        cls.flac = (PACK / cls.sample).read_bytes()
        cls.server = subprocess.Popen(
            [sys.executable, "-u", str(ROOT / "scripts/serve_listening_pack.py"),
             "--dir", str(PACK), "--host", "127.0.0.1", "--port", "0"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
        )
        cls.addClassCleanup(cls.server.stdout.close)
        cls.addClassCleanup(cls.server.wait, timeout=5)
        cls.addClassCleanup(cls.server.terminate)
        cls.port = int(re.search(r":(\d+)/$", cls.server.stdout.readline().strip())[1])

    def request(self, method, path="/", **headers):
        connection = HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            connection.request(method, path, headers=headers)
            response = connection.getresponse()
            return response.status, response.headers, response.read()
        finally:
            connection.close()

    def test_live_page(self):
        self.assertEqual(self.page, PACK / "index.html")
        ids = [s["segment_id"] for s in self.manifest]
        self.assertEqual(len(set(ids)), 11)
        self.assertEqual(self.parser.segments, ids)
        self.assertEqual([s["segment_id"] for s in self.payload["segments"]], ids)
        self.assertEqual(self.payload["audio_id"], "live")
        self.assertEqual(list(self.payload["models"]), MODELS)
        self.assertNotIn("undefined", self.parser.payload)
        paths = [r["clips"][mid]["path"] for r in self.manifest for mid in MODELS]
        self.assertEqual(len(set(paths)), 121)
        self.assertEqual([a["src"] for a in self.parser.players], paths)
        self.assertEqual([s["clips"][mid]["path"] for s in self.payload["segments"] for mid in MODELS], paths)
        for audio in self.parser.players:
            self.assertIn("controls", audio)
            self.assertEqual(audio["preload"], "metadata")
            path = Path(audio["src"])
            self.assertFalse(path.is_absolute())
            self.assertNotIn("..", path.parts)
            self.assertEqual(path.suffix, ".flac")
            self.assertTrue((PACK / path).is_file(), path)
        for url in self.parser.resources:
            self.assertFalse(urlsplit(url).netloc or urlsplit(url).scheme, url)

    def test_clip_diagnostics_match_source(self):
        fields = {
            "activity": ("rms_dbfs", "ab_pc", "ab_pq", "ced_music_mean"),
            "asr": ("qwen_asr_text",), "nvasr": ("nvasr_tags",),
            "anomalies": ("anomaly_tags", "keep_for_lipsync"),
            "omni": ("has_bgm", "bgm_has_singer_vocal", "bgm_level", "reason_zh"),
        }
        for mid in MODELS:
            for name, keys in fields.items():
                rows = map(json.loads, (EVAL / mid / f"{name}.jsonl").read_text().splitlines())
                source = {r["segment_id"]: r for r in rows}
                for seg in self.payload["segments"]:
                    clip, expected = seg["clips"][mid], source[seg["segment_id"]]
                    self.assertEqual([clip[k] for k in keys], [expected[k] for k in keys])

    def test_transcript_is_data(self):
        data = strict_json(self.parser.payload)
        text = "</script><audio src='unexpected'> & 人声"
        data["segments"][0]["clips"]["raw"]["qwen_asr_text"] = text
        parsed = PageParser()
        parsed.feed(render_page(data))
        self.assertEqual(len(parsed.players), 121)
        self.assertEqual(strict_json(parsed.payload)["segments"][0]["clips"]["raw"]["qwen_asr_text"], text)

    def test_full_responses(self):
        status, headers, body = self.request("GET")
        self.assertEqual(status, 200)
        self.assertEqual(headers.get_content_type(), "text/html")
        self.assertEqual(body, self.page.read_bytes())
        status, headers, body = self.request("GET", "/" + self.sample)
        self.assertEqual(status, 200)
        self.assertEqual(headers["Content-Type"], "audio/flac")
        self.assertEqual(headers["Accept-Ranges"], "bytes")
        self.assertEqual(int(headers["Content-Length"]), len(self.flac))
        self.assertEqual(body, self.flac)

    def test_ranges(self):
        size = len(self.flac)
        for spec, start, end in [("0-1023", 0, 1023), ("123-456", 123, 456),
                                 ("-200", size - 200, size - 1), ("1000-", 1000, size - 1),
                                 (f"{size - 1}-{size}", size - 1, size - 1)]:
            with self.subTest(spec=spec):
                status, headers, body = self.request("GET", "/" + self.sample, Range="bytes=" + spec)
                self.assertEqual(status, 206)
                self.assertEqual(headers["Content-Range"], f"bytes {start}-{end}/{size}")
                self.assertEqual(int(headers["Content-Length"]), end - start + 1)
                self.assertEqual(headers["Accept-Ranges"], "bytes")
                self.assertEqual(headers["Content-Type"], "audio/flac")
                self.assertEqual(body, self.flac[start:end + 1])

    def test_head_and_rejected_ranges(self):
        size = len(self.flac)
        status, headers, body = self.request("HEAD", "/" + self.sample)
        self.assertEqual((status, int(headers["Content-Length"]), body), (200, size, b""))
        status, headers, body = self.request("HEAD", "/" + self.sample, Range="bytes=8-19")
        self.assertEqual((status, headers["Content-Length"], body), (206, "12", b""))
        self.assertEqual(headers["Content-Range"], f"bytes 8-19/{size}")
        for spec in [f"{size}-", "5-2", "-0", "oops", "0-1,3-4"]:
            status, headers, body = self.request("GET", "/" + self.sample, Range="bytes=" + spec)
            self.assertEqual((status, headers["Content-Range"], body), (416, f"bytes */{size}", b""))

    def test_root_boundary(self):
        for path in ["/../summary.json", "/%2e%2e%2fsummary.json", "/..%5csummary.json"]:
            self.assertEqual(self.request("GET", path)[0], 403)
        self.assertEqual(self.request("GET", "/absent.flac")[0], 404)


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


class VideoPackTests(unittest.TestCase):
    buckets = ["H1_bg_singing_only", "H2_speech_over_bg_singing", "H3_multi_speaker_costream",
               "H4_paralinguistic_bgm", "H5_pure_inst_or_clean"]
    candidate = "urgent26_bsrnn_flow_48k"

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.outputs = Path(temp.name)
        self.pack = self.outputs / "reports/bench_v2/listening_pack"
        self.pack.mkdir(parents=True)
        self.video = "口型 #1.mp4"
        (self.pack / self.video).write_bytes(bytes(range(64)))
        (self.pack / "clip.flac").touch()
        runs = {mid: {} for mid in MODELS[:4] + list(LABELS)[11:]}
        runs[self.candidate].update(active_speech_gain_db=3.5)
        runs["clapsep"].update(core=True, recommended=True, description="<模型>",
                               active_speech_gain_db=30, lip_to_nonlip_contrast_db=9.3)
        runs["tfgridnet_urgent25"].update(core=False, recommended=False, active_speech_gain_db=-18)
        for run in runs.values():
            run.update(native_sr=48000, rtf=0.1)
        (self.pack.parent / "summary.json").write_text(json.dumps({"audio_id": "bench_v2", "runs": runs}))
        self.segments = [
            dict(audio_id="bench_v2", segment_id=f"s{i}", start_sec=0, end_sec=2, duration_sec=2,
                 bucket=bucket, clips={mid: {"path": "clip.flac"} for mid in runs})
            for i, bucket in enumerate(self.buckets)
        ]
        self.segments[0].update(video_path=self.video, note="<闭嘴>", source_id="主播 & A",
                                v2_bucket=self.buckets[1])
        self.segments[1].update(bucket="B1_speech_bgm", v2_bucket=self.buckets[1])
        self.manifest = self.pack / "manifest.jsonl"
        write_rows(self.manifest, self.segments)
        self.eval = self.outputs / "eval/bench_v2"
        diagnostics = dict(activity=dict(ab_pc=0, ab_pq=0, ced_music_mean=0),
                           anomalies=dict(keep_for_lipsync=True, anomaly_tags=[]),
                           asr=dict(qwen_asr_text=""), nvasr=dict(nvasr_tags=[]),
                           omni=dict(has_bgm=True, bgm_has_singer_vocal=True, bgm_level=2, reason_zh=""))
        for mid in runs:
            directory = self.eval / mid
            directory.mkdir(parents=True)
            for name, values in diagnostics.items():
                rows = [dict(segment_id=s["segment_id"], **values) for s in self.segments]
                if name == "activity":
                    for row, rms in zip(rows, [-90, -10, -22, -27, None]):
                        row["rms_dbfs"] = rms
                if name == "anomalies":
                    rows[0].update(keep_for_lipsync=False, anomaly_tags=["no_target_lip_activity"])
                write_rows(directory / f"{name}.jsonl", rows)
        self.asd = [dict(segment_id=s["segment_id"], face_present_ratio=1, lip_active_ratio=i / 10,
                         asd_score_mean=0.37, non_lip_audio_leak_ratio=0.75, lip_active_audio_drop_ratio=0.1,
                         video_lip_usable=True) for i, s in enumerate(self.segments)]
        self.asd[0].update(cal_non_lip_leak=0, cal_lip_drop=0.08)
        self.asd_path = self.eval / self.candidate / "video_asd.jsonl"
        write_rows(self.asd_path, reversed(self.asd))

    def build(self):
        return build_listening_page("bench_v2", self.outputs).read_text(encoding="utf-8")

    def parse(self):
        html = self.build()
        parser = PageParser()
        parser.feed(html)
        return html, parser, strict_json(parser.payload)

    def test_optional_video_and_buckets(self):
        html, parser, _ = self.parse()
        self.assertEqual(len(parser.videos), 1)
        video = parser.videos[0]
        self.assertTrue({"muted", "controls", "playsinline"} <= video.keys())
        self.assertEqual((video["preload"], video["src"]), ("metadata", quote(self.video)))
        self.assertIn('id="video-sync" type="checkbox" checked', html)
        self.assertIn("&lt;闭嘴&gt;", html)
        self.assertIn("主播 &amp; A", html)
        for i, bucket in enumerate(self.buckets):
            self.assertIn(f'data-segment="s{i}" data-bucket="{bucket}"', html)
            self.assertIn(f'data-filter="{bucket}"', html)
        self.assertIn("H3 · 多人连麦串音（左屏目标）", html)

    def test_video_path_validation(self):
        outside = self.outputs / "outside.mp4"
        outside.touch()
        (self.pack / "link.mp4").symlink_to(outside)
        for path in [str(self.pack / self.video), "sub/../" + self.video, "link.mp4",
                     "missing.mp4", "clip.flac", ""]:
            with self.subTest(path=path):
                self.segments[0]["video_path"] = path
                write_rows(self.manifest, self.segments)
                with self.assertRaisesRegex(ValueError, "Invalid MP4 path"):
                    self.build()

    def test_asd_alignment_and_chips(self):
        html, _, payload = self.parse()
        for seg, row in zip(payload["segments"], self.asd):
            clip = seg["clips"][self.candidate]
            self.assertNotIn("lip_active_ratio", seg["clips"]["raw"])
            for key in row.keys() - {"segment_id"}:
                self.assertEqual(clip[key], row[key])
            for key in ["cal_non_lip_leak", "cal_lip_drop"]:
                self.assertEqual(clip[key], row.get(key))
        for text in ["闭嘴漏音（校准） 0.000", "闭嘴漏音 0.750", "唇动时丢音（校准） 0.080", "唇动时丢音 0.100",
                     "唇动占比 0.400", "ASD 均分 0.370", "口型可用 是", "过滤 · 无目标唇动"]:
            self.assertIn(text, html)

    def test_asd_duplicate_and_missing(self):
        for rows, error in [(self.asd + self.asd[:1], "duplicate s0"), (self.asd[1:], "missing .*s0")]:
            with self.subTest(error=error):
                write_rows(self.asd_path, rows)
                with self.assertRaisesRegex(ValueError, error):
                    self.build()

    def test_model_gains_and_overrides(self):
        html, _, payload = self.parse()
        models = payload["models"]
        for mid, expected in [(self.candidate, [3.5] * 5), ("raw", [20, -6, -2, 3, None]),
                              ("clapsep", [24] * 5), ("tfgridnet_urgent25", [-12] * 5)]:
            self.assertEqual([s["clips"][mid]["gain_db"] for s in payload["segments"]], expected)
        self.assertEqual([m["label"] for m in models.values()],
                         "M0 M8 M5 M4 N1 N2 N3 N4a N4b N5 N6 N6+ N7 N7+ H1 H2 H3".split())
        self.assertEqual([m["label"] for m in models.values() if m["core"]],
                         "M0 N2 N3 N5 N7+ H1 H2 H3".split())
        self.assertEqual({mid for mid, m in models.items() if m["recommended"]}, {"zipenhancer_16k", "clapsep"})
        for text in ["★ N5 clapsep", "&lt;模型&gt;", "唇动/闭嘴电平差 9.3 dB",
                     "核心对比 (Raw + N2 + N3 + N5 + N7+ + H1 + H2 + H3)"]:
            self.assertIn(text, html)

    def test_mp4_range_response(self):
        # Feed a wire-format HTTP request through the handler without opening a port.
        request = f"GET /{quote(self.video)} HTTP/1.0\r\nRange: bytes=8-19\r\n\r\n".encode()
        wire = BytesIO()
        client = Mock()
        client.makefile.return_value = BytesIO(request)
        client.sendall.side_effect = wire.write
        with patch.object(PackHandler, "log_message"):
            PackHandler(client, ("127.0.0.1", 0), None, directory=self.pack)
        client.makefile.return_value = BytesIO(wire.getvalue())
        with HTTPResponse(client) as response:
            response.begin()
            self.assertEqual(response.status, 206)
            self.assertEqual(response.headers["Content-Type"], "video/mp4")
            self.assertEqual(response.headers["Content-Range"], "bytes 8-19/64")
            self.assertEqual(response.headers["Accept-Ranges"], "bytes")
            self.assertEqual(response.headers["Content-Length"], "12")
            self.assertEqual(response.read(), bytes(range(8, 20)))


if __name__ == "__main__":
    unittest.main()
