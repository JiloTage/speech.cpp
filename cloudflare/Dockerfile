FROM ubuntu:24.04 AS base
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl && rm -rf /var/lib/apt/lists/*

FROM base AS weights
RUN curl -fSL --retry 3 -o /irodori-tts-v5-mf.gguf https://huggingface.co/sakasegawa/Irodori-TTS-v5-Small-MF-GGUF/resolve/6b7f6db8ff613a2c176af66abca74abef3164246/Irodori-TTS-1.3B-MF-v5-Q8_0.gguf && \
    echo "4f490910588f6ca63165a397c822f7435d438830bbcbb68b36682c96b163d507  /irodori-tts-v5-mf.gguf" | sha256sum -c -

FROM base AS build
RUN apt-get update && apt-get install -y --no-install-recommends cmake ninja-build g++ git patch python3
WORKDIR /src
COPY . .
RUN cmake -G Ninja -B build -DSPEECH_IRODORI_CPU=ON -DGGML_NATIVE=OFF -DGGML_CPU_ALL_VARIANTS=OFF -DGGML_AVX512=OFF -DCMAKE_BUILD_TYPE=Release && \
    cmake --build build --target speech-cli irodori-window-check -j4 && build/irodori-window-check

FROM build AS comparison
RUN cmake --build build --target irodori-avx2-check -j4
RUN g++ -std=c++17 -O2 -pthread -Dirodori=packed_irodori -Ibuild/packed/src checks/irodori-tts/packed-window.cpp build/libirodori-packed.a -o /check-window
RUN cmake -S build/_deps/irodori_src-src -B reference-build -G Ninja && cmake --build reference-build --target irodori-cpu -j4
COPY --from=weights /irodori-tts-v5-mf.gguf /models/irodori-tts-v5-mf.gguf
ENTRYPOINT ["python3","cloudflare/compare.py"]

FROM ubuntu:24.04
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY --from=build /src/build/speech /usr/local/bin/speech
COPY --from=build /src/build/_deps/irodori_src-src/LICENSE /licenses/irodori-cpu.txt
COPY LICENSE /licenses/speech.txt
COPY --from=weights /irodori-tts-v5-mf.gguf /models/irodori-tts-v5-mf.gguf
USER 1000:1000
ENV SPEECH_IRODORI_CPU=auto
EXPOSE 8080
ENTRYPOINT ["speech","serve","/models/irodori-tts-v5-mf.gguf","--host","0.0.0.0","--port","8080","--device","cpu","--threads","4","--no-warmup"]
