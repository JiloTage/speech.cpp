// Check authentication, routing and audio streaming with npm test.
import assert from "node:assert/strict";
import test from "node:test";
import proxy from "./proxy.js";

function serve(path, { method = "GET", token = "Bearer secret", body, key = "secret", fetch } = {}) {
    const headers = {
        Authorization: token,
        Cookie: "session=private",
        "cf-container-target-port": "9999",
        "Content-Type": "application/json",
    };
    const request = new Request("https://example.org" + path, { method, headers, body });
    return proxy.fetch(request, {
        SPEECH_API_KEY: key,
        SPEECH: {
            getByName() {
                assert.ok(fetch, "Rejected requests must not wake the container.");
                return { fetch };
            },
        },
    });
}

test("both endpoints fail closed before contacting the container", async () => {
    for (const [method, path] of [["GET", "/health"], ["POST", "/v1/audio/speech"]]) {
        assert.equal((await serve(path, { method, key: "" })).status, 503);
        for (const token of ["", "Bearer wrong!", "secret"]) {
            const response = await serve(path, { method, token });
            assert.equal(response.status, 401);
            assert.equal(response.headers.get("WWW-Authenticate"), "Bearer");
        }
    }
});

test("other endpoints and methods never reach the server", async () => {
    assert.equal((await serve("/v1/models")).status, 404);
    assert.equal((await serve("/health", { method: "POST" })).status, 404);
    assert.equal((await serve("/v1/audio/speech")).status, 404);
});

test("health reports upstream readiness", async () => {
    const response = await serve("/health", {
        fetch(request) {
            assert.equal(request.method, "GET");
            assert.equal(new URL(request.url).pathname, "/health");
            return new Response("starting", { status: 503 });
        },
    });
    assert.equal(response.status, 503);
    assert.equal(await response.text(), "starting");
});

test("speech forwards JSON without credentials and streams PCM before the producer closes", async () => {
    const body = JSON.stringify({ input: "Hello", response_format: "pcm" });
    let producer;
    let cancelled = false;
    const stream = new ReadableStream({
        start(controller) { producer = controller; },
        cancel() { cancelled = true; },
    });
    const response = await serve("/v1/audio/speech?private=1", {
        method: "POST",
        body,
        async fetch(request) {
            assert.equal(request.method, "POST");
            assert.equal(new URL(request.url).pathname, "/v1/audio/speech");
            assert.equal(new URL(request.url).search, "");
            assert.deepEqual([...request.headers], [["content-type", "application/json"]]);
            assert.equal(await request.text(), body);
            return new Response(stream, { headers: { "X-Speech-Seed": "7" } });
        },
    });
    assert.equal(response.headers.get("X-Speech-Seed"), "7");
    const reader = response.body.getReader();
    producer.enqueue(Uint8Array.of(1, 2));
    assert.deepEqual((await reader.read()).value, Uint8Array.of(1, 2));
    await reader.cancel();
    assert.equal(cancelled, true);
});
