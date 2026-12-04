import { describe, expect, it } from "vitest";
import type { ChatEvent, ChatSource } from "@/lib/api/chat-stream";
import {
  chatReducer,
  initialChatState,
  isStreaming,
  type ChatAction,
  type ChatState,
} from "./chat-reducer";

const ACME: ChatSource = { documentPath: "cv.md", headingPath: ["Experience", "Acme"] };

function deepFreeze<T>(value: T): T {
  if (value && typeof value === "object") {
    for (const nested of Object.values(value)) deepFreeze(nested);
    Object.freeze(value);
  }
  return value;
}

function run(actions: ChatAction[], state: ChatState = initialChatState): ChatState {
  return actions.reduce(chatReducer, state);
}

function asked(id: string, question = "What does Jane Doe do?"): ChatAction {
  return { type: "asked", id, question };
}

function received(event: ChatEvent): ChatAction {
  return { type: "received", event };
}

const done = (stopReason = "end_turn", sources: ChatSource[] = []): ChatAction =>
  received({ type: "done", sources, stopReason });

function lastMessage(state: ChatState) {
  return state.messages[state.messages.length - 1];
}

describe("initialChatState", () => {
  it("has no messages and is not streaming", () => {
    expect(initialChatState.messages).toEqual([]);
    expect(isStreaming(initialChatState)).toBe(false);
  });
});

describe("asked", () => {
  it("adds the question and an empty streaming answer", () => {
    const state = run([asked("1", "What does Jane Doe do?")]);

    expect(state.messages).toEqual([
      { id: "1:question", role: "user", text: "What does Jane Doe do?" },
      {
        id: "1:answer",
        role: "assistant",
        text: "",
        citations: [],
        sources: [],
        status: "streaming",
      },
    ]);
  });

  it("trims the question", () => {
    const state = run([asked("1", "  \n What does Jane Doe do?\t ")]);

    expect(state.messages[0]).toMatchObject({ text: "What does Jane Doe do?" });
  });

  it("keeps Polish characters and emoji in the question", () => {
    const state = run([asked("1", "Czy Jane zna język Rust? Zażółć 🚀")]);

    expect(state.messages[0]).toMatchObject({ text: "Czy Jane zna język Rust? Zażółć 🚀" });
  });

  it.each(["", "   ", "\n\t "])("ignores an empty question (%j)", (question) => {
    const state = run([asked("1", question)]);

    expect(state).toBe(initialChatState);
  });

  it("ignores a new question while an answer is still streaming", () => {
    const streaming = run([asked("1")]);

    const state = chatReducer(streaming, asked("2", "Another question"));

    expect(state).toBe(streaming);
  });

  it("accepts a new question once the previous answer is finished", () => {
    const state = run([asked("1"), done(), asked("2", "Where does Jane live?")]);

    expect(state.messages.map((message) => message.id)).toEqual([
      "1:question",
      "1:answer",
      "2:question",
      "2:answer",
    ]);
    expect(isStreaming(state)).toBe(true);
  });

  it("accepts a new question after an error or a cancellation", () => {
    const afterError = run([asked("1"), received({ type: "error", code: "internal_error" })]);
    const afterCancel = run([asked("1"), { type: "cancelled" }]);

    expect(chatReducer(afterError, asked("2")).messages).toHaveLength(4);
    expect(chatReducer(afterCancel, asked("2")).messages).toHaveLength(4);
  });
});

describe("received", () => {
  it("appends text to the streaming answer", () => {
    const state = run([
      asked("1"),
      received({ type: "text", text: "Jane Doe " }),
      received({ type: "text", text: "works at Acme. Zażółć 🚀" }),
    ]);

    expect(lastMessage(state)).toMatchObject({
      text: "Jane Doe works at Acme. Zażółć 🚀",
      status: "streaming",
    });
  });

  it("appends citations in order", () => {
    const other: ChatSource = { documentPath: "cv.md", headingPath: ["Skills"] };

    const state = run([
      asked("1"),
      received({ type: "citation", source: ACME, citedText: "Senior engineer at Acme" }),
      received({ type: "citation", source: other, citedText: "TypeScript" }),
    ]);

    expect(lastMessage(state)).toMatchObject({
      citations: [
        { source: ACME, citedText: "Senior engineer at Acme" },
        { source: other, citedText: "TypeScript" },
      ],
    });
  });

  it("sets the sources and finishes on done", () => {
    const state = run([
      asked("1"),
      received({ type: "text", text: "Jane" }),
      done("end_turn", [ACME]),
    ]);

    expect(lastMessage(state)).toMatchObject({ text: "Jane", sources: [ACME], status: "done" });
    expect(isStreaming(state)).toBe(false);
  });

  it.each([
    ["end_turn", "done"],
    ["max_tokens", "truncated"],
    ["refusal", "refused"],
    ["stop_sequence", "done"],
    ["something_new", "done"],
  ])("maps stop reason %s to status %s", (stopReason, status) => {
    const state = run([asked("1"), done(stopReason)]);

    expect(lastMessage(state)).toMatchObject({ status });
  });

  it("marks the answer as failed on error, keeping the text received so far", () => {
    const state = run([
      asked("1"),
      received({ type: "text", text: "Jane Doe works" }),
      received({ type: "error", code: "model_unavailable" }),
    ]);

    expect(lastMessage(state)).toMatchObject({
      text: "Jane Doe works",
      status: "error",
      errorCode: "model_unavailable",
    });
    expect(isStreaming(state)).toBe(false);
  });

  it("does not set an error code on a successful answer", () => {
    const state = run([asked("1"), done()]);

    expect(lastMessage(state)).not.toHaveProperty("errorCode");
  });

  it("ignores events when nothing was asked", () => {
    const state = chatReducer(initialChatState, received({ type: "text", text: "stray" }));

    expect(state).toBe(initialChatState);
  });

  it.each<[string, ChatAction]>([
    ["text", received({ type: "text", text: "late" })],
    ["citation", received({ type: "citation", source: ACME, citedText: "late" })],
    ["done", done("max_tokens", [ACME])],
    ["error", received({ type: "error", code: "internal_error" })],
  ])("ignores a %s event after the answer finished", (_, action) => {
    const finished = run([asked("1"), received({ type: "text", text: "Jane" }), done()]);

    const state = chatReducer(finished, action);

    expect(state).toBe(finished);
  });

  it("ignores events after the answer was cancelled", () => {
    const cancelled = run([asked("1"), { type: "cancelled" }]);

    const state = chatReducer(cancelled, received({ type: "text", text: "late" }));

    expect(state).toBe(cancelled);
  });
});

describe("cancelled", () => {
  it("marks a streaming answer as cancelled, keeping its text", () => {
    const state = run([
      asked("1"),
      received({ type: "text", text: "Jane" }),
      { type: "cancelled" },
    ]);

    expect(lastMessage(state)).toMatchObject({ text: "Jane", status: "cancelled" });
    expect(isStreaming(state)).toBe(false);
  });

  it("changes nothing when no answer is streaming", () => {
    const finished = run([asked("1"), done()]);

    expect(chatReducer(finished, { type: "cancelled" })).toBe(finished);
    expect(chatReducer(initialChatState, { type: "cancelled" })).toBe(initialChatState);
  });
});

describe("isStreaming", () => {
  it("is true only while the last answer is streaming", () => {
    expect(isStreaming(run([asked("1")]))).toBe(true);
    expect(isStreaming(run([asked("1"), done()]))).toBe(false);
  });
});

describe("conversation", () => {
  it("never mutates the previous state", () => {
    const before = deepFreeze(run([asked("1"), received({ type: "text", text: "Jane" })]));
    const snapshot = structuredClone(before);

    run(
      [
        received({ type: "text", text: " Doe" }),
        received({ type: "citation", source: ACME, citedText: "Acme" }),
        done("end_turn", [ACME]),
        asked("2"),
        { type: "cancelled" },
      ],
      before,
    );

    expect(before).toEqual(snapshot);
  });

  it("leaves earlier messages untouched", () => {
    const first = run([asked("1"), received({ type: "text", text: "First answer" }), done()]);

    const state = run(
      [asked("2"), received({ type: "text", text: "Second" }), { type: "cancelled" }],
      first,
    );

    expect(state.messages[0]).toBe(first.messages[0]);
    expect(state.messages[1]).toBe(first.messages[1]);
  });

  it("keeps every message of a long conversation in order", () => {
    const actions: ChatAction[] = [];
    for (let turn = 1; turn <= 20; turn++) {
      actions.push(
        asked(String(turn), `Question ${turn}`),
        received({ type: "text", text: `Answer ${turn}` }),
        done(),
      );
    }

    const state = run(actions);

    expect(state.messages).toHaveLength(40);
    expect(state.messages.map((message) => message.text)).toEqual(
      Array.from({ length: 20 }, (_, index) => [
        `Question ${index + 1}`,
        `Answer ${index + 1}`,
      ]).flat(),
    );
  });
});
