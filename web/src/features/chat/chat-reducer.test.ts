import { describe, expect, it } from "vitest";
import type { ChatEvent, ChatSource } from "@/lib/api/chat-stream";
import {
  chatReducer,
  initialChatState,
  isStreaming,
  type AssistantMessage,
  type ChatAction,
  type ChatState,
  type Feedback,
  type Rating,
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

const done = (
  stopReason = "end_turn",
  sources: ChatSource[] = [],
  requestId: string | null = null,
): ChatAction => received({ type: "done", sources, stopReason, requestId });

function lastMessage(state: ChatState) {
  return state.messages[state.messages.length - 1];
}

describe("initialChatState", () => {
  it("has no messages and is not streaming", () => {
    expect(initialChatState.messages).toEqual([]);
    expect(isStreaming(initialChatState)).toBe(false);
  });

  it("has no conversation id", () => {
    expect(initialChatState.conversationId).toBeNull();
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
        requestId: null,
        feedback: { rating: null, sending: null, failed: false },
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

  it("stores the request id of the answer on done", () => {
    const state = run([asked("1"), done("end_turn", [], "3f2b8c1e-7a4d-4e6f-9b0a-1c2d3e4f5a6b")]);

    expect(lastMessage(state)).toMatchObject({
      status: "done",
      requestId: "3f2b8c1e-7a4d-4e6f-9b0a-1c2d3e4f5a6b",
    });
  });

  it("keeps the request id null when done has none", () => {
    const state = run([asked("1"), done("end_turn", [], null)]);

    expect(lastMessage(state)).toMatchObject({ status: "done", requestId: null });
  });

  it("leaves the feedback empty when the answer finishes", () => {
    const state = run([asked("1"), done("end_turn", [], "req-1")]);

    expect(lastMessage(state)).toMatchObject({
      feedback: { rating: null, sending: null, failed: false },
    });
  });

  it("keeps the request id null when the answer fails", () => {
    const state = run([asked("1"), received({ type: "error", code: "internal_error" })]);

    expect(lastMessage(state)).toMatchObject({ status: "error", requestId: null });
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

// --- feedback ---------------------------------------------------------------

const NO_FEEDBACK: Feedback = { rating: null, sending: null, failed: false };

function rated(messageId: string, rating: Rating): ChatAction {
  return { type: "rated", messageId, rating };
}

function ratingSaved(messageId: string, rating: Rating): ChatAction {
  return { type: "ratingSaved", messageId, rating };
}

function ratingFailed(messageId: string, rating: Rating): ChatAction {
  return { type: "ratingFailed", messageId, rating };
}

/** A finished turn whose answer the API gave a request id, so it can be rated. */
function answered(id: string, stopReason = "end_turn"): ChatAction[] {
  return [
    asked(id),
    received({ type: "text", text: `Answer ${id}` }),
    done(stopReason, [], `req-${id}`),
  ];
}

// For states the reducer can't reach by itself (e.g. a streaming answer that already has an id)
function stateWith(overrides: Partial<AssistantMessage>): ChatState {
  return {
    conversationId: null,
    messages: [
      { id: "1:question", role: "user", text: "What does Jane Doe do?" },
      {
        id: "1:answer",
        role: "assistant",
        text: "Jane Doe is an engineer.",
        citations: [],
        sources: [],
        status: "done",
        requestId: "req-1",
        feedback: NO_FEEDBACK,
        ...overrides,
      },
    ],
  };
}

function feedbackOf(state: ChatState, messageId: string): Feedback | undefined {
  const message = state.messages.find((candidate) => candidate.id === messageId);
  return message?.role === "assistant" ? message.feedback : undefined;
}

describe("rated", () => {
  it("starts sending the rating of a finished answer", () => {
    const state = run([...answered("1"), rated("1:answer", "up")]);

    expect(feedbackOf(state, "1:answer")).toEqual({ rating: null, sending: "up", failed: false });
  });

  it.each([
    ["end_turn", "done"],
    ["max_tokens", "truncated"],
    ["refusal", "refused"],
  ])("accepts a rating for an answer that ended with %s (%s)", (stopReason) => {
    const state = run([...answered("1", stopReason), rated("1:answer", "down")]);

    expect(feedbackOf(state, "1:answer")).toEqual({ rating: null, sending: "down", failed: false });
  });

  it("clears an earlier failure when the visitor tries again", () => {
    const failed = run([...answered("1"), rated("1:answer", "up"), ratingFailed("1:answer", "up")]);

    const state = chatReducer(failed, rated("1:answer", "up"));

    expect(feedbackOf(state, "1:answer")).toEqual({ rating: null, sending: "up", failed: false });
  });

  it("keeps the saved rating while a different one is being sent", () => {
    const saved = run([...answered("1"), rated("1:answer", "up"), ratingSaved("1:answer", "up")]);

    const state = chatReducer(saved, rated("1:answer", "down"));

    expect(feedbackOf(state, "1:answer")).toEqual({ rating: "up", sending: "down", failed: false });
  });

  it("rates an older answer and leaves every other message untouched", () => {
    const before = run([...answered("1"), ...answered("2")]);

    const state = chatReducer(before, rated("1:answer", "up"));

    expect(feedbackOf(state, "1:answer")).toEqual({ rating: null, sending: "up", failed: false });
    expect(state.messages[0]).toBe(before.messages[0]);
    expect(state.messages[2]).toBe(before.messages[2]);
    expect(state.messages[3]).toBe(before.messages[3]);
  });

  it("rates an older answer while a newer one is still streaming", () => {
    const before = run([...answered("1"), asked("2")]);

    const state = chatReducer(before, rated("1:answer", "down"));

    expect(feedbackOf(state, "1:answer")).toEqual({ rating: null, sending: "down", failed: false });
    expect(lastMessage(state)).toBe(lastMessage(before));
    expect(isStreaming(state)).toBe(true);
  });

  it("changes nothing for a message that doesn't exist", () => {
    const before = run(answered("1"));

    expect(chatReducer(before, rated("9:answer", "up"))).toBe(before);
    expect(chatReducer(initialChatState, rated("1:answer", "up"))).toBe(initialChatState);
  });

  it("changes nothing for a user message", () => {
    const before = run(answered("1"));

    expect(chatReducer(before, rated("1:question", "up"))).toBe(before);
  });

  it("changes nothing for an answer without a request id", () => {
    const before = run([asked("1"), done("end_turn", [], null)]);

    expect(chatReducer(before, rated("1:answer", "up"))).toBe(before);
  });

  it.each(["streaming", "error", "cancelled"] as const)(
    "changes nothing for an answer that is %s",
    (status) => {
      const before = stateWith({ status });

      expect(chatReducer(before, rated("1:answer", "up"))).toBe(before);
    },
  );

  it("changes nothing for the answer that is still streaming", () => {
    const before = run([asked("1"), received({ type: "text", text: "Jane" })]);

    expect(chatReducer(before, rated("1:answer", "up"))).toBe(before);
  });

  it.each<[Rating, Rating]>([
    ["up", "up"],
    ["up", "down"],
    ["down", "up"],
  ])("ignores %s while %s is still being sent", (sending, next) => {
    const before = stateWith({ feedback: { rating: null, sending, failed: false } });

    expect(chatReducer(before, rated("1:answer", next))).toBe(before);
  });

  it("ignores the rating that is already saved", () => {
    const before = stateWith({ feedback: { rating: "up", sending: null, failed: false } });

    expect(chatReducer(before, rated("1:answer", "up"))).toBe(before);
  });

  it("sends the saved rating again after a later change failed", () => {
    const before = stateWith({ feedback: { rating: "up", sending: null, failed: true } });

    const state = chatReducer(before, rated("1:answer", "up"));

    expect(feedbackOf(state, "1:answer")).toEqual({ rating: "up", sending: "up", failed: false });
  });
});

describe("ratingSaved", () => {
  it("stores the rating that was being sent", () => {
    const state = run([...answered("1"), rated("1:answer", "up"), ratingSaved("1:answer", "up")]);

    expect(feedbackOf(state, "1:answer")).toEqual({ rating: "up", sending: null, failed: false });
  });

  it("changes a saved thumbs up to a thumbs down", () => {
    const state = run([
      ...answered("1"),
      rated("1:answer", "up"),
      ratingSaved("1:answer", "up"),
      rated("1:answer", "down"),
      ratingSaved("1:answer", "down"),
    ]);

    expect(feedbackOf(state, "1:answer")).toEqual({ rating: "down", sending: null, failed: false });
  });

  it("ignores a confirmation when nothing is being sent", () => {
    const before = stateWith({ feedback: { rating: "up", sending: null, failed: false } });

    expect(chatReducer(before, ratingSaved("1:answer", "down"))).toBe(before);
    expect(chatReducer(before, ratingSaved("1:answer", "up"))).toBe(before);
  });

  it("ignores a confirmation of a different rating than the one being sent", () => {
    const before = stateWith({ feedback: { rating: null, sending: "down", failed: false } });

    expect(chatReducer(before, ratingSaved("1:answer", "up"))).toBe(before);
  });

  it("ignores a confirmation for an unknown message or a user message", () => {
    const before = stateWith({ feedback: { rating: null, sending: "up", failed: false } });

    expect(chatReducer(before, ratingSaved("9:answer", "up"))).toBe(before);
    expect(chatReducer(before, ratingSaved("1:question", "up"))).toBe(before);
  });

  it("changes only the rated answer", () => {
    const before = run([...answered("1"), ...answered("2"), rated("1:answer", "up")]);

    const state = chatReducer(before, ratingSaved("1:answer", "up"));

    expect(state.messages[0]).toBe(before.messages[0]);
    expect(state.messages[2]).toBe(before.messages[2]);
    expect(state.messages[3]).toBe(before.messages[3]);
  });
});

describe("ratingFailed", () => {
  it("marks the rating as failed with nothing saved yet", () => {
    const state = run([...answered("1"), rated("1:answer", "up"), ratingFailed("1:answer", "up")]);

    expect(feedbackOf(state, "1:answer")).toEqual({ rating: null, sending: null, failed: true });
  });

  it("keeps the previously saved rating when a change fails", () => {
    const state = run([
      ...answered("1"),
      rated("1:answer", "up"),
      ratingSaved("1:answer", "up"),
      rated("1:answer", "down"),
      ratingFailed("1:answer", "down"),
    ]);

    expect(feedbackOf(state, "1:answer")).toEqual({ rating: "up", sending: null, failed: true });
  });

  it("ignores a failure when nothing is being sent", () => {
    const before = stateWith({ feedback: { rating: "up", sending: null, failed: false } });

    expect(chatReducer(before, ratingFailed("1:answer", "up"))).toBe(before);
  });

  it("ignores a failure of a different rating than the one being sent", () => {
    const before = stateWith({ feedback: { rating: null, sending: "up", failed: false } });

    expect(chatReducer(before, ratingFailed("1:answer", "down"))).toBe(before);
  });

  it("ignores a failure for an unknown message or a user message", () => {
    const before = stateWith({ feedback: { rating: null, sending: "up", failed: false } });

    expect(chatReducer(before, ratingFailed("9:answer", "up"))).toBe(before);
    expect(chatReducer(before, ratingFailed("1:question", "up"))).toBe(before);
  });
});

describe("feedback", () => {
  it("never mutates the previous state", () => {
    const before = deepFreeze(run([...answered("1"), ...answered("2")]));
    const snapshot = structuredClone(before);

    const after = run(
      [
        rated("1:answer", "up"),
        ratingSaved("1:answer", "up"),
        rated("1:answer", "down"),
        ratingFailed("1:answer", "down"),
        rated("2:answer", "down"),
        ratingSaved("2:answer", "down"),
      ],
      before,
    );

    expect(before).toEqual(snapshot);
    expect(feedbackOf(after, "1:answer")).toEqual({ rating: "up", sending: null, failed: true });
    expect(feedbackOf(after, "2:answer")).toEqual({ rating: "down", sending: null, failed: false });
  });
});

// --- conversation id, reset and restore ----------------------------------------

const CONVERSATION_ID = "6f1c2d3e-4a5b-4c6d-8e7f-9a0b1c2d3e4f";
const OTHER_CONVERSATION_ID = "0a1b2c3d-4e5f-4a6b-8c7d-9e0f1a2b3c4d";

function conversation(conversationId: string): ChatAction {
  return received({ type: "conversation", conversationId });
}

describe("received conversation", () => {
  it("sets the conversation id while an answer is streaming", () => {
    const state = run([asked("1"), conversation(CONVERSATION_ID)]);

    expect(state.conversationId).toBe(CONVERSATION_ID);
  });

  it("leaves the messages unchanged (same array)", () => {
    const streaming = run([asked("1"), received({ type: "text", text: "Jane" })]);

    const state = chatReducer(streaming, conversation(CONVERSATION_ID));

    expect(state.messages).toBe(streaming.messages);
    expect(isStreaming(state)).toBe(true);
  });

  it("sets the conversation id when no answer is streaming", () => {
    const finished = run([asked("1"), done()]);

    const state = chatReducer(finished, conversation(CONVERSATION_ID));

    expect(state.conversationId).toBe(CONVERSATION_ID);
    expect(state.messages).toBe(finished.messages);
  });

  it("sets the conversation id on an empty chat", () => {
    const state = chatReducer(initialChatState, conversation(CONVERSATION_ID));

    expect(state).toEqual({ messages: [], conversationId: CONVERSATION_ID });
  });

  it("replaces the id with a later one", () => {
    const state = run([
      asked("1"),
      conversation(CONVERSATION_ID),
      done(),
      asked("2"),
      conversation(OTHER_CONVERSATION_ID),
    ]);

    expect(state.conversationId).toBe(OTHER_CONVERSATION_ID);
  });

  it("does not mutate the previous state", () => {
    const before = deepFreeze(run([asked("1")]));
    const snapshot = structuredClone(before);

    chatReducer(before, conversation(CONVERSATION_ID));

    expect(before).toEqual(snapshot);
  });
});

describe("conversation id across other actions", () => {
  const withId = (): ChatState =>
    run([asked("1"), conversation(CONVERSATION_ID), ...answered("1").slice(1)]);

  it("keeps the id when a new question is asked", () => {
    const state = chatReducer(withId(), asked("2", "Where does Jane live?"));

    expect(state.conversationId).toBe(CONVERSATION_ID);
    expect(isStreaming(state)).toBe(true);
  });

  it("keeps the id through text, citations and done", () => {
    const state = run(
      [
        asked("2"),
        received({ type: "text", text: "Jane" }),
        received({ type: "citation", source: ACME, citedText: "Acme" }),
        done("end_turn", [ACME], "req-2"),
      ],
      withId(),
    );

    expect(state.conversationId).toBe(CONVERSATION_ID);
  });

  it("keeps the id after an error", () => {
    const state = run([asked("2"), received({ type: "error", code: "internal_error" })], withId());

    expect(state.conversationId).toBe(CONVERSATION_ID);
  });

  it("keeps the id after a cancellation", () => {
    const state = run([asked("2"), { type: "cancelled" }], withId());

    expect(state.conversationId).toBe(CONVERSATION_ID);
  });

  it("keeps the id through rating an answer", () => {
    const state = run(
      [rated("1:answer", "up"), ratingSaved("1:answer", "up"), rated("1:answer", "down")],
      withId(),
    );

    expect(state.conversationId).toBe(CONVERSATION_ID);
    expect(feedbackOf(state, "1:answer")).toEqual({ rating: "up", sending: "down", failed: false });
  });

  it("keeps the id when a rating fails", () => {
    const state = run([rated("1:answer", "up"), ratingFailed("1:answer", "up")], withId());

    expect(state.conversationId).toBe(CONVERSATION_ID);
  });
});

describe("reset", () => {
  it("returns the initial state after a finished conversation", () => {
    const finished = run([asked("1"), conversation(CONVERSATION_ID), ...answered("1").slice(1)]);

    const state = chatReducer(finished, { type: "reset" });

    expect(state).toBe(initialChatState);
  });

  it("returns the initial state while an answer is streaming", () => {
    const streaming = run([asked("1"), conversation(CONVERSATION_ID)]);

    const state = chatReducer(streaming, { type: "reset" });

    expect(state).toBe(initialChatState);
    expect(state.messages).toEqual([]);
    expect(state.conversationId).toBeNull();
  });

  it("returns the initial state when the chat is already empty", () => {
    expect(chatReducer(initialChatState, { type: "reset" })).toBe(initialChatState);
  });

  it("drops a conversation id that has no messages", () => {
    const onlyId = chatReducer(initialChatState, conversation(CONVERSATION_ID));

    expect(chatReducer(onlyId, { type: "reset" })).toBe(initialChatState);
  });
});

describe("restored", () => {
  const saved = (): ChatState => ({
    ...stateWith({ feedback: { rating: "up", sending: null, failed: false } }),
    conversationId: CONVERSATION_ID,
  });

  it("replaces an empty chat with the restored one", () => {
    const restored = saved();

    const state = chatReducer(initialChatState, { type: "restored", state: restored });

    expect(state).toBe(restored);
  });

  it("replaces an empty chat that already has a conversation id", () => {
    const onlyId = chatReducer(initialChatState, conversation(OTHER_CONVERSATION_ID));
    const restored = saved();

    const state = chatReducer(onlyId, { type: "restored", state: restored });

    expect(state).toBe(restored);
  });

  it("restores an empty chat too", () => {
    const state = chatReducer(initialChatState, { type: "restored", state: initialChatState });

    expect(state).toEqual(initialChatState);
  });

  it("ignores a restore that arrives after the visitor already asked something", () => {
    const asking = run([asked("9", "A brand new question")]);

    const state = chatReducer(asking, { type: "restored", state: saved() });

    expect(state).toBe(asking);
  });

  it("ignores a restore into a finished conversation", () => {
    const finished = run([asked("1"), conversation(OTHER_CONVERSATION_ID), done()]);

    const state = chatReducer(finished, { type: "restored", state: saved() });

    expect(state).toBe(finished);
    expect(state.conversationId).toBe(OTHER_CONVERSATION_ID);
  });

  it("lets the visitor continue the restored chat", () => {
    const restored = chatReducer(initialChatState, { type: "restored", state: saved() });

    const state = chatReducer(restored, asked("2", "Where does Jane live?"));

    expect(state.messages).toHaveLength(4);
    expect(state.conversationId).toBe(CONVERSATION_ID);
  });
});
