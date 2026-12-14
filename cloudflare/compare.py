"""Compare both engines with the same weights, settings and CPU allocation."""
import base64
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

model = "/models/irodori-tts-v5-mf.gguf"
text = "明日の東京は晴れです。"
flags = set(Path("/proc/cpuinfo").read_text().split())
precision = "f32"
if {"avx512f", "avx512bw", "avx512vl"} <= flags:
    if "avx512_vnni" in flags:
        precision = "int8"
    elif "avx512_bf16" in flags:
        precision = "bf16"
print("precision", precision, flush=True)


def receive(p):
    line = p.stdout.readline()
    if not line:
        raise RuntimeError(f"worker exited: {p.poll()}")
    msg = json.loads(line)
    if msg["type"] == "error":
        raise RuntimeError(msg)
    return msg


def trial(p, label, sentence, cancel=False, instructions=None):
    request = dict(type="synthesize", id=label, text=sentence, voice="none", seed=42, steps=4)
    if instructions is not None:
        request["instructions"] = instructions
    start = time.monotonic()
    print(json.dumps(request), file=p.stdin, flush=True)
    audio = bytearray()
    chunks = []
    while True:
        msg = receive(p)
        elapsed = time.monotonic() - start
        assert msg["id"] == label, msg["id"]
        if msg["type"] == "chunk":
            data = base64.b64decode(msg["pcm"], validate=True)
            assert len(data) and len(data) % 2 == 0
            chunks.append([round(elapsed, 5), len(data)])
            audio.extend(data)
            if cancel and len(chunks) == 1:
                print(json.dumps(dict(type="cancel", id=label)), file=p.stdin, flush=True)
        if msg["type"] in ("end", "cancelled"):
            break
    assert msg["type"] == ("cancelled" if cancel else "end"), msg
    assert chunks and any(audio)
    if not cancel:
        assert len(audio) == msg["samples"] * 2, msg
    duration = len(audio) / 96000
    print(json.dumps(dict(label=label, text=sentence, instructions=instructions, chunks=chunks, seconds=duration,
                          elapsed=elapsed, rtfx=duration/elapsed, sha256=hashlib.sha256(audio).hexdigest(),
                          terminal=msg), ensure_ascii=False), flush=True)
    return audio


modes = ["reference", "off", precision]
if {"avx2", "fma", "f16c"} <= flags:
    subprocess.run(["build/irodori-avx2-check"], check=True)
    subprocess.run(["/check-window", model, "avx2"], check=True)
    modes.append("avx2")

for mode in modes:
    ref = mode == "reference"
    cmd = ["reference-build/irodori-cpu" if ref else "build/speech", "worker", model, "--threads", "4"]
    cmd += ["--precision", precision] if ref else ["--device", "cpu"]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                          env=dict(os.environ, SPEECH_IRODORI_CPU=mode)) as p:
        try:
            assert receive(p)["type"] == "ready"
            first = trial(p, mode + "-first", text)
            second = trial(p, mode + "-repeat", text)
            assert first == second
            for i in range(3):
                assert trial(p, mode + "-repeat-" + str(i), text) == first
            if mode in (precision, "avx2"):
                continuation = "はい。今日は何をしましょうか。"
                style = "落ち着いて自然に話してください。"
                styled = trial(p, "continue", continuation, instructions=style)
                trial(p, "interrupt", "こんにちは。こちらは途中で停止するための長い文章です。", True)
                assert trial(p, "resume", text) == first
                if mode == "avx2":
                    assert trial(p, "cached", continuation, instructions=style) == styled
                    assert trial(p, "changed", continuation, instructions="元気よく話してください。") != styled
                    assert trial(p, "restored", continuation, instructions=style) == styled
        finally:
            p.stdin.close()
            p.wait(timeout=20)

subprocess.run(["/check-window", model, precision], check=True)
