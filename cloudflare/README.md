# Streaming Irodori v5 Small MF on Cloudflare Containers

This fork keeps speech.cpp's server, request validation, voice handling, length prediction,
continuations, cancellation and PCM sink. The Linux build can load the packed DiT and
decoder from [irodori-cpu](https://github.com/nyosegawa/irodori-cpu/tree/0a6682ba966c2331b38c477e4624da4b025a5b9c)
(Apache-2.0). The build pins and verifies the source archive, patches attention for
speech history and isolates the CPU code in a separate namespace. Its thread setting
is local to the calling thread. The rest of the library keeps the original ggml path.

## Build and test on Linux amd64

From a checkout with submodules initialized, run:

```sh
git submodule update --init ggml
docker build --platform linux/amd64 -f cloudflare/Dockerfile -t speech .
docker run --rm --cpus=4 --memory=12g -p 127.0.0.1:8080:8080 speech
# In another terminal
python3 cloudflare/smoke.py
docker build --platform linux/amd64 -f cloudflare/Dockerfile --target comparison -t compare .
docker run --rm --network none --cpus=4 --memory=12g compare
```

The image contains the SHA-256 checked Q8_0 model from the speech.cpp catalog.
No inference request requires a model download. Use the model under its
[terms](https://huggingface.co/Aratako/Irodori-TTS-v5-Small-MF).
The comparison stage runs the original CPU worker, ggml and the packed implementation
in sequence. On AVX2/FMA/F16C hosts it also checks the new kernels against the
plain implementation and forces AVX2 for a separate run, even on AVX-512 hosts.
The original worker uses portable FP32 on hosts without AVX-512. The test prints the input, time and size of each chunk, end-to-end generation
rate (audio seconds per wall second) and a PCM hash. It checks repeatability within
each engine, a continuation, cancellation and recovery. The HTTP test reports
delivery gaps assuming playback starts immediately. It does not measure speaker
output, intelligibility or a user's perception of pauses.

For a native build set `-DSPEECH_IRODORI_CPU=ON` with Linux GCC, CMake and patch.
The runtime variable `SPEECH_IRODORI_CPU` defaults to `off` outside the image.
The image sets `auto`, which selects INT8 on AVX-512 VNNI, then BF16 on AVX-512 BF16,
then FP32 on AVX-512 F/BW/VL, then AVX2 with FMA and F16C, otherwise ggml.
The AVX2 path expands Q8_0 to half precision at load time and accumulates in FP32.
Use `avx2` to force this path, `off` to compare ggml,
or `f32`, `bf16`, `int8` for explicit tests on compatible hardware.
Check stderr for the actual selection. Only CPU v5 MF layout 5 Q8_0 or F16
uses the new path. Packed weights add memory alongside the existing ggml model.
Precision changes may change pronunciation and samples at the same seed.

The packed decoder normally starts with up to 0.48 s of audio on AVX2 or
0.32 s on AVX-512. A continuation starts with up to 0.32 s. The next windows
grow as the decoder gets ahead of playback. History supplies context without replaying it.

With up to four steps, the packed CPU server streams an opening of at least
0.68 s immediately when the next synthesis pass is planned for at most 8 s.
This can lengthen the pause between sentences. For shorter openings, longer
continuations or more steps, it may hold the opening while it starts the next
sentence. During that sentence the packed
sampler checks after each transformer block whether the opening can cover
the remaining work, even when generating with a single step. This can delay the first audio
but reduces gaps between sentences. Slow machines and network delays can
still interrupt playback. Cancellation is checked between sampling steps
and output windows, including while the opening is held.

The loaded model keeps the most recent nonempty style's tokens and encoded
state in memory for reuse. With a reference it also keeps one set of attention
keys and values for the speaker and style. Only matching inputs reuse them.
The model recomputes the text and prefix for each pass. Neither cache holds
reply audio, and both are discarded when the model unloads.

## Deploy

Use Workers Paid with Containers enabled and Docker running. Select the intended
account with CLOUDFLARE_ACCOUNT_ID. From cloudflare/ run:

```sh
npm ci
npm test
npx wrangler deploy --dry-run --containers-rollout none
npm run deploy
npx wrangler secret put SPEECH_API_KEY
```

Use a long random secret kept server-side. Before it is configured the Worker
returns 503. Only authenticated GET /health and POST /v1/audio/speech reach the
single named standard-4 instance. It sleeps after ten idle minutes and cannot
access the public Internet. Startup loads the model with `--no-warmup`. The first request pays any lazy initialization cost.
Both health checks and synthesis can start billable container usage.
Set SPEECH_URL to the Worker origin and SPEECH_API_KEY in the environment
of the test client, then run `python3 smoke.py`. For streaming send
`{"input":"明日の東京は晴れです。","voice":"none","response_format":"pcm","seed":42,"steps":4}`
with Content-Type application/json and Authorization Bearer authentication.
Audio is 48 kHz signed 16-bit little-endian mono. The Worker forwards the
response stream without waiting for a complete WAV. Keep the token out of browser code.
The Worker does not expose administrative routes or store recordings.
