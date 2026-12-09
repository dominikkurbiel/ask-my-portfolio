/**
 * The hand-written client for POST /api/chat, the one streaming endpoint.
 *
 * Generated clients can't read a stream, so this file does three things:
 * - `createSseParser` turns arbitrary pieces of the response into complete SSE messages;
 * - `toChatEvent` validates each message and maps it to a typed, camelCase `ChatEvent`
 *   (the server's snake_case shapes stop here);
 * - `streamChat` sends the question and yields events as they arrive. Failures become an
 *   `error` event with a code; it never throws.
 */
import type { ChatRequest } from "@/lib/api/generated/model";

export type SseMessage = { event: string; data: string };

export type ChatSource = { documentPath: string; headingPath: string[] };

export type ChatEvent =
  // Always first: the conversation this question belongs to (send it with the next question)
  | { type: "conversation"; conversationId: string }
  | { type: "text"; text: string }
  | { type: "citation"; source: ChatSource; citedText: string }
  // requestId: how to refer to this answer later (feedback); null if the server sent none
  | { type: "done"; sources: ChatSource[]; stopReason: string; requestId: string | null }
  | { type: "error"; code: string };

// --- SSE parsing -----------------------------------------------------------------------

/**
 * An incremental parser of the Server-Sent Events format: `push` any piece of the stream,
 * get back the events completed so far. The unfinished rest waits in a buffer.
 */
export function createSseParser(): { push(chunk: string): SseMessage[] } {
  let buffer = "";
  let eventName = "";
  let dataLines: string[] = [];

  function dispatch(messages: SseMessage[]) {
    if (dataLines.length > 0) {
      messages.push({ event: eventName || "message", data: dataLines.join("\n") });
    }
    eventName = "";
    dataLines = [];
  }

  function processLine(line: string, messages: SseMessage[]) {
    if (line === "") return dispatch(messages); // an empty line ends an event
    if (line.startsWith(":")) return; // a comment, e.g. a keep-alive
    const colon = line.indexOf(":");
    const field = colon === -1 ? line : line.slice(0, colon);
    let value = colon === -1 ? "" : line.slice(colon + 1);
    if (value.startsWith(" ")) value = value.slice(1);
    if (field === "event") eventName = value;
    else if (field === "data") dataLines.push(value);
    // other fields (id, retry) are not used by this API
  }

  return {
    push(chunk) {
      buffer += chunk;
      const messages: SseMessage[] = [];
      const lineEnd = /\r\n|\r|\n/g;
      let start = 0;
      for (let match = lineEnd.exec(buffer); match; match = lineEnd.exec(buffer)) {
        // A "\r" at the very end may be the first half of "\r\n": wait for the next chunk
        if (match[0] === "\r" && match.index === buffer.length - 1) break;
        processLine(buffer.slice(start, match.index), messages);
        start = match.index + match[0].length;
      }
      buffer = buffer.slice(start);
      return messages;
    },
  };
}

// --- Validation and mapping --------------------------------------------------------------

const INVALID: ChatEvent = { type: "error", code: "invalid_response" };

type Json = Record<string, unknown>;

function isObject(value: unknown): value is Json {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function toSource(value: unknown): ChatSource | null {
  if (!isObject(value)) return null;
  const { document_path: documentPath, heading_path: headingPath } = value;
  if (typeof documentPath !== "string") return null;
  if (!Array.isArray(headingPath) || !headingPath.every((part) => typeof part === "string")) {
    return null;
  }
  return { documentPath, headingPath: headingPath as string[] };
}

/** The typed event for an SSE message; `null` for events this client doesn't know. */
export function toChatEvent(message: SseMessage): ChatEvent | null {
  if (!["conversation", "text", "citation", "done", "error"].includes(message.event)) return null;

  let payload: unknown;
  try {
    payload = JSON.parse(message.data);
  } catch {
    return INVALID;
  }
  if (!isObject(payload)) return INVALID;

  switch (message.event) {
    case "conversation":
      return typeof payload.conversation_id === "string"
        ? { type: "conversation", conversationId: payload.conversation_id }
        : INVALID;
    case "text":
      return typeof payload.text === "string" ? { type: "text", text: payload.text } : INVALID;
    case "citation": {
      const source = toSource(payload.source);
      if (source === null || typeof payload.cited_text !== "string") return INVALID;
      return { type: "citation", source, citedText: payload.cited_text };
    }
    case "done": {
      if (!Array.isArray(payload.sources) || typeof payload.stop_reason !== "string") {
        return INVALID;
      }
      const sources = payload.sources.map(toSource);
      if (sources.some((source) => source === null)) return INVALID;
      return {
        type: "done",
        sources: sources as ChatSource[],
        stopReason: payload.stop_reason,
        // Only feedback needs it: a missing or odd id disables rating, never the answer
        requestId: typeof payload.request_id === "string" ? payload.request_id : null,
      };
    }
    default:
      return typeof payload.code === "string" ? { type: "error", code: payload.code } : INVALID;
  }
}

// --- Streaming ---------------------------------------------------------------------------

function isAbort(error: unknown): boolean {
  return isObject(error) && error.name === "AbortError";
}

/**
 * Ask a question and yield the answer's events as they arrive.
 *
 * Ends after `done` or `error`. Every failure is reported as one final `error` event
 * (`request_failed`, `network_error`, `stream_interrupted`, `invalid_response` or the server's
 * code). Aborting through `signal` ends it quietly: the visitor cancelled on purpose.
 */
export async function* streamChat(
  question: string,
  options: { signal?: AbortSignal; conversationId?: string | null; fetch?: typeof fetch } = {},
): AsyncGenerator<ChatEvent> {
  const fetchImpl = options.fetch ?? globalThis.fetch;
  // The first question has no conversation yet: the server starts one
  const body: ChatRequest = options.conversationId
    ? { question, conversation_id: options.conversationId }
    : { question };

  let response: Response;
  try {
    response = await fetchImpl("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
      body: JSON.stringify(body),
      signal: options.signal,
    });
  } catch (error) {
    if (!isAbort(error)) yield { type: "error", code: "network_error" };
    return;
  }

  if (!response.ok) {
    yield { type: "error", code: "request_failed" };
    return;
  }
  if (response.body === null) {
    yield { type: "error", code: "stream_interrupted" };
    return;
  }

  // TextDecoderStream keeps a multi-byte character split across chunks ("ż", emoji) whole
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  const parser = createSseParser();
  try {
    for (;;) {
      let chunk: ReadableStreamReadResult<string>;
      try {
        chunk = await reader.read();
      } catch (error) {
        if (!isAbort(error)) yield { type: "error", code: "stream_interrupted" };
        return;
      }
      if (chunk.done) break;
      for (const message of parser.push(chunk.value)) {
        const event = toChatEvent(message);
        if (event === null) continue;
        yield event;
        // The answer is complete: stop reading even if the server keeps the connection open
        if (event.type === "done" || event.type === "error") return;
      }
    }
    // The body ended before the answer did
    yield { type: "error", code: "stream_interrupted" };
  } finally {
    // Release the connection whatever happened (finished, failed or abandoned by the caller)
    await reader.cancel().catch(() => {});
  }
}
