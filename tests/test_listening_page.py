"""End-to-end acceptance tests for the live listening pack, using only stdlib."""

from html.parser import HTMLParser
from http.client import HTTPConnection
import json
from pathlib import Path
import re
import subprocess
import sys
import unittest
from urllib.parse import urlsplit

from src.eval.build_listening_page import build_listening_page, render_page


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
        self.resources = []
        self.payload = ""
        self.in_payload = False

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "article":
            self.segments.append(attrs["data-segment"])
        if tag == "audio":
            self.players.append(attrs)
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


if __name__ == "__main__":
    unittest.main()
