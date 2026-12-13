import { timingSafeEqual } from "node:crypto";

const encoder = new TextEncoder();

export default {
    async fetch(request, env) {
        if (!env.SPEECH_API_KEY?.trim()) {
            return new Response("Set the SPEECH_API_KEY Worker secret.", { status: 503 });
        }
        const actual = encoder.encode(request.headers.get("Authorization") ?? "");
        const expected = encoder.encode(`Bearer ${env.SPEECH_API_KEY}`);
        if (actual.length !== expected.length || !timingSafeEqual(actual, expected)) {
            return new Response("Provide a valid bearer token.", {
                status: 401,
                headers: { "WWW-Authenticate": "Bearer" },
            });
        }

        const { pathname } = new URL(request.url);
        const health = request.method === "GET" && pathname === "/health";
        const speech = request.method === "POST" && pathname === "/v1/audio/speech";
        if (!health && !speech) return new Response("Unknown endpoint.", { status: 404 });

        // The container library accepts a port override header, so only forward the payload type.
        const headers = new Headers();
        if (request.headers.has("Content-Type")) headers.set("Content-Type", request.headers.get("Content-Type"));
        const upstream = new Request(`http://speech${pathname}`, {
            method: request.method,
            headers,
            body: request.body,
            duplex: "half",
            signal: request.signal,
        });
        return env.SPEECH.getByName("irodori").fetch(upstream);
    },
};
