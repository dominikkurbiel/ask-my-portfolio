// @vitest-environment jsdom
import { act, renderHook, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { ChatEvent } from "@/lib/api/chat-stream";
import type { AssistantMessage, ChatState } from "./chat-reducer";
import { CHAT_STORAGE_KEY } from "./chat-storage";
import { useChat } from "./use-chat";

const streamChat = vi.fn();
const sendFeedback = vi.fn();

vi.mock("@/lib/api/chat-stream", () => ({
  streamChat: (...args: unknown[]) => streamChat(...args),
}));
vi.mock("@/lib/api/generated", () => ({
  sendFeedback: (...args: unknown[]) => sendFeedback(...args),
}));

const REQUEST_ID = "3f2b8c1e-7a4d-4e6f-9b0a-1c2d3e4f5a6b";
const DONE: ChatEvent = {
  type: "done",
  sources: [],
  stopReason: "end_turn",
  requestId: REQUEST_ID,
};

/** A stream the test feeds by hand: push events, then end it. Records the abort signal. */
function controlledStream() {
  const queue: (ChatEvent | null)[] = [];
  let wake: (() => void) | null = null;
  let signal: AbortSignal | undefined;
  async function* events(): AsyncGenerator<ChatEvent> {
    for (;;) {
      if (queue.length === 0) await new Promise<void>((resolve) => (wake = resolve));
      const next = queue.shift();
      if (next === null || next === undefined) return;
      yield next;
    }
  }
  function feed(item: ChatEvent | null) {
    queue.push(item);
    wake?.();
    wake = null;
  }
  return {
    start: (_question: string, options: { signal: AbortSignal }) => {
      signal = options.signal;
      return events();
    },
    push: (event: ChatEvent) => feed(event),
    end: () => feed(null),
    signal: () => signal,
  };
}

function lastAnswer(state: ChatState): AssistantMessage {
  const last = state.messages.at(-1);
  if (last?.role !== "assistant") throw new Error("the last message is not an answer");
  return last;
}

/** Ask a question and let its stream finish with `events`. */
async function finishedAnswer(events: ChatEvent[] = [{ type: "text", text: "Yes." }, DONE]) {
  const stream = controlledStream();
  streamChat.mockImplementationOnce(stream.start);
  const hook = renderHook(() => useChat());
  let asking: Promise<void> = Promise.resolve();
  act(() => {
    asking = hook.result.current.ask("Did she build a billing service?");
  });
  for (const event of events) stream.push(event);
  stream.end();
  await act(() => asking);
  return hook;
}

beforeEach(() => {
  streamChat.mockReset();
  sendFeedback.mockReset();
  // The hook keeps the chat in localStorage: each test starts without a saved chat
  window.localStorage.clear();
});

afterEach(() => {
  vi.restoreAllMocks();
});

describe("useChat: asking", () => {
  it("starts one stream when ask is called twice before a re-render", async () => {
    const stream = controlledStream();
    streamChat.mockImplementation(stream.start);
    const { result } = renderHook(() => useChat());

    let first: Promise<void> = Promise.resolve();
    let second: Promise<void> = Promise.resolve();
    act(() => {
      first = result.current.ask("First question?");
      second = result.current.ask("First question?");
    });
    stream.end();
    await act(() => Promise.all([first, second]).then(() => undefined));

    expect(streamChat).toHaveBeenCalledTimes(1);
  });

  it("keeps a late event of a stopped answer out of the next answer", async () => {
    const first = controlledStream();
    streamChat.mockImplementationOnce(first.start);
    const { result } = renderHook(() => useChat());
    let firstAsk: Promise<void> = Promise.resolve();
    act(() => {
      firstAsk = result.current.ask("First question?");
    });
    first.push({ type: "text", text: "Jane " });
    await waitFor(() => expect(lastAnswer(result.current.state).text).toBe("Jane "));
    act(() => result.current.stop());

    const second = controlledStream();
    streamChat.mockImplementationOnce(second.start);
    let secondAsk: Promise<void> = Promise.resolve();
    act(() => {
      secondAsk = result.current.ask("Second question?");
    });
    // The first stream was already reading when the visitor stopped: one more event arrives
    first.push({ type: "text", text: "late text" });
    first.end();
    await act(() => firstAsk);
    second.push({ type: "text", text: "Second answer." });
    second.end();
    await act(() => secondAsk);

    const [, cancelled, , answer] = result.current.state.messages;
    expect(cancelled).toMatchObject({ status: "cancelled", text: "Jane " });
    expect(answer).toMatchObject({ text: "Second answer." });
    expect(first.signal()?.aborted).toBe(true);
  });

  it("can ask again once an answer has finished", async () => {
    const { result } = await finishedAnswer();
    const next = controlledStream();
    streamChat.mockImplementationOnce(next.start);

    let asking: Promise<void> = Promise.resolve();
    act(() => {
      asking = result.current.ask("Another question?");
    });
    next.end();
    await act(() => asking);

    expect(streamChat).toHaveBeenCalledTimes(2);
  });

  it("can ask again right after stopping", async () => {
    const stream = controlledStream();
    streamChat.mockImplementationOnce(stream.start);
    const { result } = renderHook(() => useChat());
    act(() => {
      void result.current.ask("First question?");
    });
    act(() => result.current.stop());

    const next = controlledStream();
    streamChat.mockImplementationOnce(next.start);
    let asking: Promise<void> = Promise.resolve();
    act(() => {
      asking = result.current.ask("Second question?");
    });
    next.end();
    stream.end();
    await act(() => asking);

    expect(streamChat).toHaveBeenCalledTimes(2);
  });

  it("aborts the stream when the component unmounts", () => {
    const stream = controlledStream();
    streamChat.mockImplementation(stream.start);
    const { result, unmount } = renderHook(() => useChat());
    act(() => {
      void result.current.ask("First question?");
    });

    unmount();

    expect(stream.signal()?.aborted).toBe(true);
  });
});

describe("useChat: rating", () => {
  it("sends a rating once, with the answer's request id", async () => {
    sendFeedback.mockResolvedValue({ status: 204 });
    const { result } = await finishedAnswer();
    const id = lastAnswer(result.current.state).id;

    act(() => result.current.rate(id, "up"));
    await waitFor(() => expect(lastAnswer(result.current.state).feedback.rating).toBe("up"));

    expect(sendFeedback).toHaveBeenCalledTimes(1);
    expect(sendFeedback).toHaveBeenCalledWith({ request_id: REQUEST_ID, rating: "up" });
  });

  it("marks the rating as failed when the server rejects it", async () => {
    sendFeedback.mockResolvedValue({ status: 404 });
    const { result } = await finishedAnswer();
    const id = lastAnswer(result.current.state).id;

    act(() => result.current.rate(id, "down"));
    await waitFor(() => expect(lastAnswer(result.current.state).feedback.failed).toBe(true));

    expect(lastAnswer(result.current.state).feedback.rating).toBeNull();
  });

  it("marks the rating as failed when the request throws, and sends again on retry", async () => {
    sendFeedback.mockRejectedValueOnce(new TypeError("offline"));
    sendFeedback.mockResolvedValueOnce({ status: 204 });
    const { result } = await finishedAnswer();
    const id = lastAnswer(result.current.state).id;

    act(() => result.current.rate(id, "up"));
    await waitFor(() => expect(lastAnswer(result.current.state).feedback.failed).toBe(true));
    act(() => result.current.rate(id, "up"));
    await waitFor(() => expect(lastAnswer(result.current.state).feedback.rating).toBe("up"));

    expect(sendFeedback).toHaveBeenCalledTimes(2);
  });

  it("sends nothing for a click the reducer ignores (the saved rating again)", async () => {
    sendFeedback.mockResolvedValue({ status: 204 });
    const { result } = await finishedAnswer();
    const id = lastAnswer(result.current.state).id;
    act(() => result.current.rate(id, "up"));
    await waitFor(() => expect(lastAnswer(result.current.state).feedback.rating).toBe("up"));

    act(() => result.current.rate(id, "up"));

    expect(sendFeedback).toHaveBeenCalledTimes(1);
  });

  it("sends nothing for an answer without a request id", async () => {
    const { result } = await finishedAnswer([
      { type: "text", text: "Yes." },
      { ...DONE, requestId: null },
    ]);
    const id = lastAnswer(result.current.state).id;

    act(() => result.current.rate(id, "up"));

    expect(sendFeedback).not.toHaveBeenCalled();
  });
});

describe("useChat: keeping the chat across reloads", () => {
  const CONVERSATION: ChatEvent = { type: "conversation", conversationId: "conv-1" };

  it("saves the chat, and a new page shows it again", async () => {
    const first = await finishedAnswer([CONVERSATION, { type: "text", text: "Yes." }, DONE]);
    first.unmount();

    const { result } = renderHook(() => useChat());

    await waitFor(() => expect(result.current.state.messages).toHaveLength(2));
    expect(result.current.state.conversationId).toBe("conv-1");
    expect(lastAnswer(result.current.state).text).toBe("Yes.");
  });

  it("sends the conversation id with the next question", async () => {
    const hook = await finishedAnswer([CONVERSATION, DONE]);
    const next = controlledStream();
    streamChat.mockImplementationOnce(next.start);

    let asking: Promise<void> = Promise.resolve();
    act(() => {
      asking = hook.result.current.ask("And after that?");
    });
    next.end();
    await act(() => asking);

    expect(streamChat).toHaveBeenLastCalledWith(
      "And after that?",
      expect.objectContaining({ conversationId: "conv-1" }),
    );
  });

  it("starting over empties the chat and forgets the saved one", async () => {
    const hook = await finishedAnswer([CONVERSATION, DONE]);

    act(() => hook.result.current.startOver());

    expect(hook.result.current.state).toEqual({ messages: [], conversationId: null });
    expect(window.localStorage.getItem(CHAT_STORAGE_KEY)).toBeNull();
    hook.unmount();
    const { result } = renderHook(() => useChat());
    await act(() => Promise.resolve());
    expect(result.current.state.messages).toEqual([]);
  });

  it("gives a question asked after a reload new ids, so its answer is the one rated", async () => {
    sendFeedback.mockResolvedValue({ status: 204 });
    const first = await finishedAnswer();
    first.unmount();
    const { result } = renderHook(() => useChat());
    await waitFor(() => expect(result.current.state.messages).toHaveLength(2));
    const next = controlledStream();
    streamChat.mockImplementationOnce(next.start);

    let asking: Promise<void> = Promise.resolve();
    act(() => {
      asking = result.current.ask("And after that?");
    });
    next.push({ type: "text", text: "Then this." });
    next.push({ ...DONE, requestId: "9a8b7c6d-5e4f-4a3b-8c2d-1e0f9a8b7c6d" });
    next.end();
    await act(() => asking);

    const ids = result.current.state.messages.map((message) => message.id);
    expect(new Set(ids).size).toBe(ids.length);
    act(() => result.current.rate(lastAnswer(result.current.state).id, "up"));
    await waitFor(() => expect(lastAnswer(result.current.state).feedback.rating).toBe("up"));
    expect(sendFeedback).toHaveBeenCalledWith({
      request_id: "9a8b7c6d-5e4f-4a3b-8c2d-1e0f9a8b7c6d",
      rating: "up",
    });
  });

  it("starts empty when the saved chat is unreadable", async () => {
    window.localStorage.setItem(CHAT_STORAGE_KEY, "not json");

    const { result } = renderHook(() => useChat());
    await act(() => Promise.resolve());

    expect(result.current.state.messages).toEqual([]);
  });
});
