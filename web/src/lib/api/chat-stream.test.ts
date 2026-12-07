import { describe, expect, it } from "vitest";
import {
  createSseParser,
  streamChat,
  toChatEvent,
  type ChatEvent,
  type SseMessage,
} from "./chat-stream";

// A sample of what POST /api/chat sends, with fictional content only.
const SAMPLE_STREAM =
  'event: text\ndata: {"text":"Jane Doe works at Acme."}\n\n' +
  'event: citation\ndata: {"source":{"document_path":"cv.md","heading_path":["Experience","Acme"]},"cited_text":"Senior engineer at Acme"}\n\n' +
  'event: text\ndata: {"text":" Zażółć gęślą jaźń 🚀"}\n\n' +
  'event: done\ndata: {"sources":[{"document_path":"cv.md","heading_path":["Experience","Acme"]}],"stop_reason":"end_turn"}\n\n';

const SAMPLE_MESSAGES: SseMessage[] = [
  { event: "text", data: '{"text":"Jane Doe works at Acme."}' },
  {
    event: "citation",
    data: '{"source":{"document_path":"cv.md","heading_path":["Experience","Acme"]},"cited_text":"Senior engineer at Acme"}',
  },
  { event: "text", data: '{"text":" Zażółć gęślą jaźń 🚀"}' },
  {
    event: "done",
    data: '{"sources":[{"document_path":"cv.md","heading_path":["Experience","Acme"]}],"stop_reason":"end_turn"}',
  },
];

const ACME = { documentPath: "cv.md", headingPath: ["Experience", "Acme"] };

function sse(event: string, data: unknown): string {
  return `event: ${event}\ndata: ${JSON.stringify(data)}\n\n`;
}

describe("createSseParser", () => {
  it("returns one message for one complete event", () => {
    const parser = createSseParser();

    const messages = parser.push('event: text\ndata: {"text":"Hi"}\n\n');

    expect(messages).toEqual([{ event: "text", data: '{"text":"Hi"}' }]);
  });

  it("returns every event of a chunk in order", () => {
    const parser = createSseParser();

    const messages = parser.push(SAMPLE_STREAM);

    expect(messages).toEqual(SAMPLE_MESSAGES);
  });

  it("returns nothing for an empty chunk", () => {
    const parser = createSseParser();

    expect(parser.push("")).toEqual([]);
  });

  it("buffers an incomplete event until it is complete", () => {
    const parser = createSseParser();

    const first = parser.push('event: text\ndata: {"te');
    const second = parser.push('xt":"Hi"}\n');
    const third = parser.push("\n");

    expect(first).toEqual([]);
    expect(second).toEqual([]);
    expect(third).toEqual([{ event: "text", data: '{"text":"Hi"}' }]);
  });

  it("gives the same events wherever the stream is split into two chunks", () => {
    for (let position = 0; position <= SAMPLE_STREAM.length; position++) {
      const parser = createSseParser();

      const messages = [
        ...parser.push(SAMPLE_STREAM.slice(0, position)),
        ...parser.push(SAMPLE_STREAM.slice(position)),
      ];

      expect(messages, `split at ${position}`).toEqual(SAMPLE_MESSAGES);
    }
  });

  it("gives the same events when the stream arrives one character at a time", () => {
    const parser = createSseParser();

    const messages = [...SAMPLE_STREAM].flatMap((character) => parser.push(character));

    expect(messages).toEqual(SAMPLE_MESSAGES);
  });

  it("accepts \\r\\n line endings", () => {
    const parser = createSseParser();

    const messages = parser.push(SAMPLE_STREAM.replaceAll("\n", "\r\n"));

    expect(messages).toEqual(SAMPLE_MESSAGES);
  });

  it("accepts \\r\\n line endings split between \\r and \\n", () => {
    const parser = createSseParser();

    const messages = [
      ...parser.push('event: text\r\ndata: {"text":"Hi"}\r'),
      ...parser.push("\n\r"),
      ...parser.push("\n"),
    ];

    expect(messages).toEqual([{ event: "text", data: '{"text":"Hi"}' }]);
  });

  it("ignores comment lines such as keep-alives", () => {
    const parser = createSseParser();

    const messages = parser.push(': keep-alive\n\nevent: text\n: note\ndata: {"text":"Hi"}\n\n');

    expect(messages).toEqual([{ event: "text", data: '{"text":"Hi"}' }]);
  });

  it('names an event without an event field "message"', () => {
    const parser = createSseParser();

    const messages = parser.push("data: hello\n\n");

    expect(messages).toEqual([{ event: "message", data: "hello" }]);
  });

  it("joins several data lines with a newline", () => {
    const parser = createSseParser();

    const messages = parser.push("event: text\ndata: first\ndata: second\n\n");

    expect(messages).toEqual([{ event: "text", data: "first\nsecond" }]);
  });

  it("removes only one space after the colon", () => {
    const parser = createSseParser();

    const messages = parser.push("event:text\ndata:  two spaces\n\nevent: text\ndata:none\n\n");

    expect(messages).toEqual([
      { event: "text", data: " two spaces" },
      { event: "text", data: "none" },
    ]);
  });

  it("produces nothing for a block without data lines", () => {
    const parser = createSseParser();

    const messages = parser.push('event: text\n\nevent: text\ndata: {"text":"Hi"}\n\n');

    expect(messages).toEqual([{ event: "text", data: '{"text":"Hi"}' }]);
  });

  it("does not carry the event name of one event over to the next", () => {
    const parser = createSseParser();

    const messages = parser.push("event: text\ndata: a\n\ndata: b\n\n");

    expect(messages).toEqual([
      { event: "text", data: "a" },
      { event: "message", data: "b" },
    ]);
  });
});

describe("toChatEvent", () => {
  it("maps a text event", () => {
    expect(toChatEvent({ event: "text", data: '{"text":"Jane Doe"}' })).toEqual({
      type: "text",
      text: "Jane Doe",
    });
  });

  it("maps a citation event to camelCase", () => {
    const message = {
      event: "citation",
      data: JSON.stringify({
        source: { document_path: "cv.md", heading_path: ["Experience", "Acme"] },
        cited_text: "Senior engineer at Acme",
      }),
    };

    expect(toChatEvent(message)).toEqual({
      type: "citation",
      source: ACME,
      citedText: "Senior engineer at Acme",
    });
  });

  it("maps a done event with its sources and stop reason", () => {
    const message = {
      event: "done",
      data: JSON.stringify({
        sources: [
          { document_path: "cv.md", heading_path: ["Experience", "Acme"] },
          { document_path: "about.md", heading_path: [] },
        ],
        stop_reason: "end_turn",
      }),
    };

    expect(toChatEvent(message)).toEqual({
      type: "done",
      sources: [ACME, { documentPath: "about.md", headingPath: [] }],
      stopReason: "end_turn",
      requestId: null,
    });
  });

  it("maps a done event without sources", () => {
    const message = { event: "done", data: '{"sources":[],"stop_reason":"max_tokens"}' };

    expect(toChatEvent(message)).toEqual({
      type: "done",
      sources: [],
      stopReason: "max_tokens",
      requestId: null,
    });
  });

  it("maps the request id of a done event", () => {
    const message = {
      event: "done",
      data: JSON.stringify({
        sources: [{ document_path: "cv.md", heading_path: ["Experience", "Acme"] }],
        stop_reason: "end_turn",
        request_id: "3f2b8c1e-7a4d-4e6f-9b0a-1c2d3e4f5a6b",
      }),
    };

    expect(toChatEvent(message)).toEqual({
      type: "done",
      sources: [ACME],
      stopReason: "end_turn",
      requestId: "3f2b8c1e-7a4d-4e6f-9b0a-1c2d3e4f5a6b",
    });
  });

  it("sets the request id to null when a done event has none", () => {
    const message = { event: "done", data: '{"sources":[],"stop_reason":"end_turn"}' };

    expect(toChatEvent(message)).toMatchObject({ type: "done", requestId: null });
  });

  it.each<[string, unknown]>([
    ["a number", 42],
    ["null", null],
    ["an object", { id: "3f2b8c1e" }],
    ["a list", ["3f2b8c1e"]],
    ["a boolean", true],
  ])("keeps a done event valid with a null request id when the id is %s", (_, requestId) => {
    const message = {
      event: "done",
      data: JSON.stringify({ sources: [], stop_reason: "end_turn", request_id: requestId }),
    };

    expect(toChatEvent(message)).toEqual({
      type: "done",
      sources: [],
      stopReason: "end_turn",
      requestId: null,
    });
  });

  it("maps an error event to its code", () => {
    expect(toChatEvent({ event: "error", data: '{"code":"budget_exceeded"}' })).toEqual({
      type: "error",
      code: "budget_exceeded",
    });
  });

  it("keeps Polish characters and emoji in text", () => {
    expect(toChatEvent({ event: "text", data: '{"text":"Zażółć gęślą jaźń 🚀"}' })).toEqual({
      type: "text",
      text: "Zażółć gęślą jaźń 🚀",
    });
  });

  it("ignores unknown event names", () => {
    expect(toChatEvent({ event: "usage", data: '{"tokens":12}' })).toBeNull();
    expect(toChatEvent({ event: "message", data: '{"text":"Hi"}' })).toBeNull();
  });

  it("turns malformed JSON into an invalid_response error", () => {
    expect(toChatEvent({ event: "text", data: '{"text":' })).toEqual({
      type: "error",
      code: "invalid_response",
    });
  });

  it.each<[string, SseMessage]>([
    ["text that is not a string", { event: "text", data: '{"text":42}' }],
    ["text payload that is not an object", { event: "text", data: '"Hi"' }],
    ["text payload that is null", { event: "text", data: "null" }],
    ["citation without a source", { event: "citation", data: '{"cited_text":"Acme"}' }],
    [
      "citation with a heading path that is not a list of strings",
      {
        event: "citation",
        data: '{"source":{"document_path":"cv.md","heading_path":[1]},"cited_text":"Acme"}',
      },
    ],
    [
      "citation without cited text",
      {
        event: "citation",
        data: '{"source":{"document_path":"cv.md","heading_path":[]}}',
      },
    ],
    [
      "done with sources that are not a list",
      { event: "done", data: '{"sources":{},"stop_reason":"end_turn"}' },
    ],
    ["done without a stop reason", { event: "done", data: '{"sources":[]}' }],
    ["error without a code", { event: "error", data: "{}" }],
  ])("turns a payload of the wrong shape (%s) into an invalid_response error", (_, message) => {
    expect(toChatEvent(message)).toEqual({ type: "error", code: "invalid_response" });
  });
});

describe("toChatEvent: conversation", () => {
  it("maps a conversation event to its id", () => {
    const event = toChatEvent({ event: "conversation", data: '{"conversation_id":"abc"}' });

    expect(event).toEqual({ type: "conversation", conversationId: "abc" });
  });

  it("maps a conversation event with a UUID id", () => {
    const id = "6f1c2d3e-4a5b-4c6d-8e7f-9a0b1c2d3e4f";

    const event = toChatEvent({
      event: "conversation",
      data: JSON.stringify({ conversation_id: id }),
    });

    expect(event).toEqual({ type: "conversation", conversationId: id });
  });

  it.each<[string, string]>([
    ["no conversation id", "{}"],
    ["a numeric conversation id", '{"conversation_id":42}'],
    ["a null conversation id", '{"conversation_id":null}'],
    ["a payload that is not an object", '"abc"'],
    ["a null payload", "null"],
    ["malformed JSON", '{"conversation_id":'],
  ])("turns a conversation event with %s into an invalid_response error", (_, data) => {
    expect(toChatEvent({ event: "conversation", data })).toEqual({
      type: "error",
      code: "invalid_response",
    });
  });
});

// --- streamChat -------------------------------------------------------------

type FetchCall = { input: unknown; init: RequestInit | undefined };

const encoder = new TextEncoder();

// Chunks are handed out one read at a time, like a network connection. The end comes only
// after the last chunk was read: controller.error() discards chunks still queued, so erroring
// up front would lose them, unlike a real connection that drops after sending some data.
function streamOf(chunks: Uint8Array[], end: "close" | "open" | Error = "close") {
  let next = 0;
  return new ReadableStream<Uint8Array>({
    pull(controller) {
      const chunk = chunks[next++];
      if (chunk !== undefined) controller.enqueue(chunk);
      else if (end === "close") controller.close();
      else if (end instanceof Error) controller.error(end);
      // "open": the server keeps the connection open and sends nothing more
    },
  });
}

function fakeFetch(respond: () => Response | Promise<Response>) {
  const calls: FetchCall[] = [];
  const fetch = (async (input: unknown, init?: RequestInit) => {
    calls.push({ input, init });
    return respond();
  }) as typeof globalThis.fetch;
  return { fetch, calls };
}

function sseResponse(chunks: (string | Uint8Array)[], end: "close" | "open" | Error = "close") {
  const bytes = chunks.map((chunk) => (typeof chunk === "string" ? encoder.encode(chunk) : chunk));
  return new Response(streamOf(bytes, end), {
    status: 200,
    headers: { "Content-Type": "text/event-stream" },
  });
}

async function collect(events: AsyncIterable<ChatEvent>): Promise<ChatEvent[]> {
  const collected: ChatEvent[] = [];
  for await (const event of events) collected.push(event);
  return collected;
}

const DONE = sse("done", { sources: [], stop_reason: "end_turn" });

describe("streamChat", () => {
  it("posts the question as JSON to /api/chat", async () => {
    const { fetch, calls } = fakeFetch(() => sseResponse([DONE]));

    await collect(streamChat("What does Jane Doe do?", { fetch }));

    expect(calls).toHaveLength(1);
    const [call] = calls;
    expect(String(call?.input)).toBe("/api/chat");
    expect(call?.init?.method).toBe("POST");
    expect(JSON.parse(String(call?.init?.body))).toEqual({ question: "What does Jane Doe do?" });
  });

  it("sends the conversation id when continuing a conversation", async () => {
    const { fetch, calls } = fakeFetch(() => sseResponse([DONE]));

    await collect(streamChat("And before Acme?", { fetch, conversationId: "abc" }));

    expect(JSON.parse(String(calls[0]?.init?.body))).toEqual({
      question: "And before Acme?",
      conversation_id: "abc",
    });
  });

  it("leaves the conversation id out when it is null", async () => {
    const { fetch, calls } = fakeFetch(() => sseResponse([DONE]));

    await collect(streamChat("Hi", { fetch, conversationId: null }));

    const body = JSON.parse(String(calls[0]?.init?.body)) as Record<string, unknown>;
    expect(body).toEqual({ question: "Hi" });
    expect(Object.keys(body)).not.toContain("conversation_id");
  });

  it("leaves the conversation id out when it is not given", async () => {
    const { fetch, calls } = fakeFetch(() => sseResponse([DONE]));

    await collect(streamChat("Hi", { fetch }));

    const body = JSON.parse(String(calls[0]?.init?.body)) as Record<string, unknown>;
    expect(Object.keys(body)).not.toContain("conversation_id");
  });

  it("yields the conversation event before the answer", async () => {
    const { fetch } = fakeFetch(() =>
      sseResponse([
        sse("conversation", { conversation_id: "abc" }),
        sse("text", { text: "Jane" }),
        DONE,
      ]),
    );

    const events = await collect(streamChat("Hi", { fetch }));

    expect(events).toEqual([
      { type: "conversation", conversationId: "abc" },
      { type: "text", text: "Jane" },
      { type: "done", sources: [], stopReason: "end_turn", requestId: null },
    ]);
  });

  it("asks for an event stream with a JSON body", async () => {
    const { fetch, calls } = fakeFetch(() => sseResponse([DONE]));

    await collect(streamChat("Hi", { fetch }));

    const headers = new Headers(calls[0]?.init?.headers);
    expect(headers.get("Content-Type")).toBe("application/json");
    expect(headers.get("Accept")).toBe("text/event-stream");
  });

  it("passes the abort signal to fetch", async () => {
    const { fetch, calls } = fakeFetch(() => sseResponse([DONE]));
    const controller = new AbortController();

    await collect(streamChat("Hi", { fetch, signal: controller.signal }));

    expect(calls[0]?.init?.signal).toBe(controller.signal);
  });

  it("sends Polish characters in the question unchanged", async () => {
    const { fetch, calls } = fakeFetch(() => sseResponse([DONE]));

    await collect(streamChat("Czy Jane zna język Rust? Zażółć 🚀", { fetch }));

    expect(JSON.parse(String(calls[0]?.init?.body))).toEqual({
      question: "Czy Jane zna język Rust? Zażółć 🚀",
    });
  });

  it("yields the events in order", async () => {
    const { fetch } = fakeFetch(() => sseResponse([SAMPLE_STREAM]));

    const events = await collect(streamChat("Hi", { fetch }));

    expect(events).toEqual([
      { type: "text", text: "Jane Doe works at Acme." },
      { type: "citation", source: ACME, citedText: "Senior engineer at Acme" },
      { type: "text", text: " Zażółć gęślą jaźń 🚀" },
      { type: "done", sources: [ACME], stopReason: "end_turn", requestId: null },
    ]);
  });

  it("yields each event as soon as it arrives, before the stream ends", async () => {
    let push: ((chunk: string) => void) | undefined;
    let close: (() => void) | undefined;
    const body = new ReadableStream<Uint8Array>({
      start(controller) {
        push = (chunk) => controller.enqueue(encoder.encode(chunk));
        close = () => controller.close();
      },
    });
    const { fetch } = fakeFetch(() => new Response(body, { status: 200 }));
    const events = streamChat("Hi", { fetch });

    push?.(sse("text", { text: "Jane" }));
    const first = await events.next();

    expect(first).toEqual({ done: false, value: { type: "text", text: "Jane" } });
    push?.(DONE);
    close?.();
    expect(await collect({ [Symbol.asyncIterator]: () => events })).toEqual([
      { type: "done", sources: [], stopReason: "end_turn", requestId: null },
    ]);
  });

  it("reassembles events split across network chunks", async () => {
    const chunks: string[] = [];
    for (let start = 0; start < SAMPLE_STREAM.length; start += 7) {
      chunks.push(SAMPLE_STREAM.slice(start, start + 7));
    }
    const { fetch } = fakeFetch(() => sseResponse(chunks));

    const events = await collect(streamChat("Hi", { fetch }));

    expect(events).toHaveLength(4);
    expect(events[3]).toEqual({
      type: "done",
      sources: [ACME],
      stopReason: "end_turn",
      requestId: null,
    });
  });

  it("decodes multi-byte characters split across network chunks", async () => {
    const bytes = encoder.encode(sse("text", { text: "ż🚀" }) + DONE);
    const start = encoder.encode('event: text\ndata: {"text":"').length;
    // split inside "ż" (2 bytes) and inside the emoji (4 bytes)
    const chunks = [
      bytes.slice(0, start + 1),
      bytes.slice(start + 1, start + 4),
      bytes.slice(start + 4),
    ];
    const { fetch } = fakeFetch(() => sseResponse(chunks));

    const events = await collect(streamChat("Hi", { fetch }));

    expect(events[0]).toEqual({ type: "text", text: "ż🚀" });
  });

  it("decodes the stream correctly when it arrives one byte at a time", async () => {
    const bytes = encoder.encode(SAMPLE_STREAM);
    const chunks = Array.from(bytes, (byte) => Uint8Array.of(byte));
    const { fetch } = fakeFetch(() => sseResponse(chunks));

    const events = await collect(streamChat("Hi", { fetch }));

    expect(events[2]).toEqual({ type: "text", text: " Zażółć gęślą jaźń 🚀" });
    expect(events).toHaveLength(4);
  });

  it("yields the request id of the done event", async () => {
    const done = sse("done", {
      sources: [],
      stop_reason: "end_turn",
      request_id: "3f2b8c1e-7a4d-4e6f-9b0a-1c2d3e4f5a6b",
    });
    const { fetch } = fakeFetch(() => sseResponse([sse("text", { text: "Jane" }), done]));

    const events = await collect(streamChat("Hi", { fetch }));

    expect(events.at(-1)).toEqual({
      type: "done",
      sources: [],
      stopReason: "end_turn",
      requestId: "3f2b8c1e-7a4d-4e6f-9b0a-1c2d3e4f5a6b",
    });
  });

  it("stops after the done event", async () => {
    const { fetch } = fakeFetch(() => sseResponse([DONE, sse("text", { text: "late" })]));

    const events = await collect(streamChat("Hi", { fetch }));

    expect(events).toEqual([
      { type: "done", sources: [], stopReason: "end_turn", requestId: null },
    ]);
  });

  it("finishes after the done event even if the connection stays open", async () => {
    const { fetch } = fakeFetch(() => sseResponse([DONE], "open"));

    const events = await collect(streamChat("Hi", { fetch }));

    expect(events).toEqual([
      { type: "done", sources: [], stopReason: "end_turn", requestId: null },
    ]);
  });

  it("stops after an error event", async () => {
    const { fetch } = fakeFetch(() =>
      sseResponse([sse("error", { code: "budget_exceeded" }), sse("text", { text: "late" })]),
    );

    const events = await collect(streamChat("Hi", { fetch }));

    expect(events).toEqual([{ type: "error", code: "budget_exceeded" }]);
  });

  it("keeps the text received before an error event", async () => {
    const { fetch } = fakeFetch(() =>
      sseResponse([sse("text", { text: "Jane" }), sse("error", { code: "model_unavailable" })]),
    );

    const events = await collect(streamChat("Hi", { fetch }));

    expect(events).toEqual([
      { type: "text", text: "Jane" },
      { type: "error", code: "model_unavailable" },
    ]);
  });

  it("skips unknown events", async () => {
    const { fetch } = fakeFetch(() =>
      sseResponse([
        ": keep-alive\n\n",
        sse("usage", { tokens: 3 }),
        sse("text", { text: "Hi" }),
        DONE,
      ]),
    );

    const events = await collect(streamChat("Hi", { fetch }));

    expect(events).toEqual([
      { type: "text", text: "Hi" },
      { type: "done", sources: [], stopReason: "end_turn", requestId: null },
    ]);
  });

  it("stops at an event with an invalid payload", async () => {
    const { fetch } = fakeFetch(() =>
      sseResponse(['event: text\ndata: {"text":\n\n', sse("text", { text: "late" }), DONE]),
    );

    const events = await collect(streamChat("Hi", { fetch }));

    expect(events).toEqual([{ type: "error", code: "invalid_response" }]);
  });

  it.each([422, 500, 503])("reports request_failed for HTTP %i", async (status) => {
    const { fetch } = fakeFetch(
      () =>
        new Response(JSON.stringify({ detail: "nope" }), {
          status,
          headers: { "Content-Type": "application/json" },
        }),
    );

    const events = await collect(streamChat("Hi", { fetch }));

    expect(events).toEqual([{ type: "error", code: "request_failed" }]);
  });

  it("reports network_error when fetch fails", async () => {
    const { fetch } = fakeFetch(() => Promise.reject(new TypeError("Failed to fetch")));

    const events = await collect(streamChat("Hi", { fetch }));

    expect(events).toEqual([{ type: "error", code: "network_error" }]);
  });

  it("reports stream_interrupted when the stream ends without done or error", async () => {
    const { fetch } = fakeFetch(() => sseResponse([sse("text", { text: "Jane" })]));

    const events = await collect(streamChat("Hi", { fetch }));

    expect(events).toEqual([
      { type: "text", text: "Jane" },
      { type: "error", code: "stream_interrupted" },
    ]);
  });

  it("reports stream_interrupted when the stream ends in the middle of an event", async () => {
    const { fetch } = fakeFetch(() =>
      sseResponse([sse("text", { text: "Jane" }), 'event: done\ndata: {"sources":[]']),
    );

    const events = await collect(streamChat("Hi", { fetch }));

    expect(events).toEqual([
      { type: "text", text: "Jane" },
      { type: "error", code: "stream_interrupted" },
    ]);
  });

  it("reports stream_interrupted for an empty body", async () => {
    const { fetch } = fakeFetch(() => sseResponse([]));

    const events = await collect(streamChat("Hi", { fetch }));

    expect(events).toEqual([{ type: "error", code: "stream_interrupted" }]);
  });

  it("reports stream_interrupted when the connection drops mid-stream", async () => {
    const { fetch } = fakeFetch(() =>
      sseResponse([sse("text", { text: "Jane" })], new TypeError("network error")),
    );

    const events = await collect(streamChat("Hi", { fetch }));

    expect(events).toEqual([
      { type: "text", text: "Jane" },
      { type: "error", code: "stream_interrupted" },
    ]);
  });

  it("finishes silently when the request is aborted before a response", async () => {
    const controller = new AbortController();
    const { fetch } = fakeFetch(() =>
      Promise.reject(new DOMException("The operation was aborted.", "AbortError")),
    );
    controller.abort();

    const events = await collect(streamChat("Hi", { fetch, signal: controller.signal }));

    expect(events).toEqual([]);
  });

  it("finishes silently, keeping earlier events, when aborted while streaming", async () => {
    const controller = new AbortController();
    const { fetch } = fakeFetch(() =>
      sseResponse(
        [sse("text", { text: "Jane" })],
        new DOMException("The operation was aborted.", "AbortError"),
      ),
    );

    const events = await collect(streamChat("Hi", { fetch, signal: controller.signal }));

    expect(events).toEqual([{ type: "text", text: "Jane" }]);
  });

  it("reports an unexpected fetch failure as one error event instead of throwing", async () => {
    const { fetch } = fakeFetch(() => Promise.reject(new Error("boom")));

    const events = await collect(streamChat("Hi", { fetch }));

    expect(events).toEqual([{ type: "error", code: expect.any(String) }]);
  });
});
