"""Probe the actual HTTP server's PCM stream, locally or through a Worker."""
import hashlib
import json
import os
import time
import urllib.request

url = os.getenv("SPEECH_URL", "http://127.0.0.1:8080")
headers = {"Content-Type": "application/json"}
if os.getenv("SPEECH_API_KEY"):
    headers["Authorization"] = "Bearer " + os.environ["SPEECH_API_KEY"]
for attempt in range(90):
    try:
        with urllib.request.urlopen(urllib.request.Request(url + "/health", headers=headers), timeout=125) as r:
            assert json.load(r)["status"] == "ok"
        break
    except urllib.error.HTTPError:
        raise
    except (urllib.error.URLError, ConnectionError):
        if attempt == 89:
            raise
        time.sleep(1)
for text in ("明日の東京は晴れです。", "こんにちは。今日は何をしましょうか。"):
    payload = dict(input=text, voice="none", response_format="pcm", stream_format="audio", seed=42, steps=4)
    req = urllib.request.Request(url + "/v1/audio/speech", data=json.dumps(payload).encode(), headers=headers)
    start = time.monotonic()
    with urllib.request.urlopen(req, timeout=180) as r:
        assert r.headers["X-Sample-Rate"] == "48000", r.headers
        pcm = bytearray()
        gaps = []
        first = None
        while data := r.read1(65536):
            now = time.monotonic()
            if first is None:
                first = now
                end = now
            if now > end:
                gaps.append(now - end)
            end = max(end, now) + len(data) / 96000
            pcm.extend(data)
        total = time.monotonic() - start
        assert len(pcm) % 2 == 0 and any(pcm)
        print(json.dumps(dict(input=text, first=first-start, elapsed=total, seconds=len(pcm)/96000,
                              rtfx=len(pcm)/96000/total, gaps=gaps, sha256=hashlib.sha256(pcm).hexdigest()),
                         ensure_ascii=False))
