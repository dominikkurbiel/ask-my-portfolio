import { describe, expect, it } from "vitest";
import type { ChatSource } from "@/lib/api/chat-stream";
import {
  chatReducer,
  initialChatState,
  type AnswerStatus,
  type AssistantMessage,
  type ChatState,
} from "./chat-reducer";
import {
  MAX_QUESTION_CHARS,
  canAsk,
  describeAnswer,
  sourceLabel,
  uniqueSources,
} from "./describe-chat";

const GENERIC_ERROR = "Something went wrong. Please try again.";

function answer(status: AnswerStatus, overrides: Partial<AssistantMessage> = {}): AssistantMessage {
  return {
    id: "1:answer",
    role: "assistant",
    text: "",
    citations: [],
    sources: [],
    status,
    ...overrides,
  };
}

function streamingState(): ChatState {
  return chatReducer(initialChatState, {
    type: "asked",
    id: "1",
    question: "What does Jane Doe do?",
  });
}

function finishedState(): ChatState {
  return chatReducer(streamingState(), {
    type: "received",
    event: { type: "done", sources: [], stopReason: "end_turn" },
  });
}

describe("MAX_QUESTION_CHARS", () => {
  it("mirrors the API guardrail of 500 characters", () => {
    expect(MAX_QUESTION_CHARS).toBe(500);
  });
});

describe("canAsk", () => {
  it("allows a question when nothing is streaming", () => {
    expect(canAsk("What does Jane Doe do?", initialChatState)).toBe(true);
  });

  it("allows a new question after the previous answer is done", () => {
    expect(canAsk("And before that?", finishedState())).toBe(true);
  });

  it("blocks a question while an answer is streaming", () => {
    expect(canAsk("What does Jane Doe do?", streamingState())).toBe(false);
  });

  it("blocks an empty question", () => {
    expect(canAsk("", initialChatState)).toBe(false);
  });

  it("blocks a question made only of whitespace", () => {
    expect(canAsk("  \n\t ", initialChatState)).toBe(false);
  });

  it("allows a question of exactly the maximum length", () => {
    expect(canAsk("a".repeat(MAX_QUESTION_CHARS), initialChatState)).toBe(true);
  });

  it("blocks a question one character over the maximum length", () => {
    expect(canAsk("a".repeat(MAX_QUESTION_CHARS + 1), initialChatState)).toBe(false);
  });

  it("measures the length after trimming surrounding whitespace", () => {
    const question = `   ${"a".repeat(MAX_QUESTION_CHARS)}   `;

    expect(canAsk(question, initialChatState)).toBe(true);
  });

  it("allows a question with Polish characters", () => {
    expect(canAsk("Gdzie Jane Doe pracowała? Zażółć gęślą jaźń.", initialChatState)).toBe(true);
  });
});

describe("describeAnswer", () => {
  it("shows a thinking notice while streaming with no text yet", () => {
    expect(describeAnswer(answer("streaming"))).toEqual({ notice: "Thinking…", tone: "info" });
  });

  it("shows no notice once streamed text has arrived", () => {
    expect(describeAnswer(answer("streaming", { text: "Jane Doe is" })).notice).toBeNull();
  });

  it("shows no notice for a finished answer", () => {
    expect(describeAnswer(answer("done", { text: "Jane Doe is an engineer." }))).toEqual({
      notice: null,
      tone: "info",
    });
  });

  it("warns that a truncated answer was cut short", () => {
    expect(describeAnswer(answer("truncated", { text: "Jane Doe" }))).toEqual({
      notice: "The answer was cut short.",
      tone: "warning",
    });
  });

  it("warns that a refused question can't be answered", () => {
    expect(describeAnswer(answer("refused"))).toEqual({
      notice: "I can't help with that question.",
      tone: "warning",
    });
  });

  it("says a cancelled answer was stopped", () => {
    expect(describeAnswer(answer("cancelled", { text: "Jane" }))).toEqual({
      notice: "Stopped.",
      tone: "info",
    });
  });

  it.each([
    ["budget_exceeded", "The assistant has reached its daily limit. Please try again tomorrow."],
    ["assistant_disabled", "The assistant is offline right now. Please try again later."],
    ["assistant_unavailable", "The assistant is offline right now. Please try again later."],
    ["question_too_long", "That question is too long. Please keep it under 500 characters."],
    ["empty_question", "Please type a question."],
    ["network_error", "Can't reach the server. Check your connection and try again."],
    ["model_unavailable", GENERIC_ERROR],
    ["internal_error", GENERIC_ERROR],
    ["stream_interrupted", GENERIC_ERROR],
    ["request_failed", GENERIC_ERROR],
    ["invalid_response", GENERIC_ERROR],
    ["some_future_code", GENERIC_ERROR],
  ])("explains the error %s to the visitor", (errorCode, notice) => {
    expect(describeAnswer(answer("error", { errorCode }))).toEqual({ notice, tone: "error" });
  });

  it("falls back to a generic error when the error code is missing", () => {
    expect(describeAnswer(answer("error"))).toEqual({ notice: GENERIC_ERROR, tone: "error" });
  });

  it.each([
    "budget_exceeded",
    "assistant_disabled",
    "assistant_unavailable",
    "question_too_long",
    "empty_question",
    "network_error",
    "model_unavailable",
    "internal_error",
    "stream_interrupted",
    "request_failed",
    "invalid_response",
    "some_future_code",
  ])("never shows the raw error code %s", (errorCode) => {
    const { notice } = describeAnswer(answer("error", { errorCode }));

    expect(notice).not.toContain(errorCode);
  });
});

describe("sourceLabel", () => {
  it("joins the document path and headings with a chevron", () => {
    const source: ChatSource = { documentPath: "cv.md", headingPath: ["Experience", "Acme"] };

    expect(sourceLabel(source)).toBe("cv.md › Experience › Acme");
  });

  it("is just the document path when there are no headings", () => {
    expect(sourceLabel({ documentPath: "cv.md", headingPath: [] })).toBe("cv.md");
  });

  it("keeps Polish characters", () => {
    const source: ChatSource = {
      documentPath: "o-mnie.md",
      headingPath: ["Doświadczenie", "Łódź – zespół żółwi"],
    };

    expect(sourceLabel(source)).toBe("o-mnie.md › Doświadczenie › Łódź – zespół żółwi");
  });
});

describe("uniqueSources", () => {
  const ACME: ChatSource = { documentPath: "cv.md", headingPath: ["Experience", "Acme"] };
  const GLOBEX: ChatSource = { documentPath: "cv.md", headingPath: ["Experience", "Globex"] };
  const README: ChatSource = { documentPath: "README.md", headingPath: [] };

  it("returns an empty list for no sources", () => {
    expect(uniqueSources([])).toEqual([]);
  });

  it("removes a source with the same document and headings", () => {
    const sources = [ACME, README, { ...ACME, headingPath: [...ACME.headingPath] }];

    expect(uniqueSources(sources)).toEqual([ACME, README]);
  });

  it("keeps the order of first occurrence", () => {
    const sources = [README, ACME, README, GLOBEX, ACME];

    expect(uniqueSources(sources)).toEqual([README, ACME, GLOBEX]);
  });

  it("treats different headings in the same document as different sources", () => {
    expect(uniqueSources([ACME, GLOBEX])).toEqual([ACME, GLOBEX]);
  });

  it("treats the same headings in different documents as different sources", () => {
    const other: ChatSource = { documentPath: "about.md", headingPath: ["Experience", "Acme"] };

    expect(uniqueSources([ACME, other])).toEqual([ACME, other]);
  });

  it("compares headings as a list, not as joined text", () => {
    const joined: ChatSource = { documentPath: "cv.md", headingPath: ["Experience › Acme"] };

    expect(uniqueSources([ACME, joined])).toEqual([ACME, joined]);
  });

  it("does not mutate its input", () => {
    const sources = [ACME, ACME, GLOBEX];
    const copy = structuredClone(sources);

    uniqueSources(sources);

    expect(sources).toEqual(copy);
  });
});
