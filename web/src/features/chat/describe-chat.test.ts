import { describe, expect, it } from "vitest";
import type { ChatSource } from "@/lib/api/chat-stream";
import {
  chatReducer,
  initialChatState,
  type AnswerStatus,
  type AssistantMessage,
  type ChatState,
  type Citation,
  type Feedback,
} from "./chat-reducer";
import {
  MAX_QUESTION_CHARS,
  canAsk,
  canRate,
  describeAnswer,
  describeFeedback,
  displayedRating,
  groupCitations,
  sourceLabel,
  type SourceQuotes,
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
    requestId: null,
    feedback: { rating: null, sending: null, failed: false },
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
    event: { type: "done", sources: [], stopReason: "end_turn", requestId: null },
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
  const CV_TITLE = "Jane Doe — Senior Software Engineer";

  it("names cv.md as CV", () => {
    expect(sourceLabel({ documentPath: "cv.md", headingPath: [] })).toBe("CV");
  });

  it("names about.md as About me", () => {
    expect(sourceLabel({ documentPath: "about.md", headingPath: [] })).toBe("About me");
  });

  it("shows any other document path as it is", () => {
    expect(sourceLabel({ documentPath: "README.md", headingPath: [] })).toBe("README.md");
  });

  it("shows a nested document path as it is", () => {
    expect(sourceLabel({ documentPath: "notes/ideas.md", headingPath: [] })).toBe("notes/ideas.md");
  });

  it("hides the document title and shows the section after the name", () => {
    const source: ChatSource = { documentPath: "cv.md", headingPath: [CV_TITLE, "Profile"] };

    expect(sourceLabel(source)).toBe("CV › Profile");
  });

  it("joins nested sections after the name with a chevron", () => {
    const source: ChatSource = {
      documentPath: "cv.md",
      headingPath: [CV_TITLE, "Work experience", "Acme Payments"],
    };

    expect(sourceLabel(source)).toBe("CV › Work experience › Acme Payments");
  });

  it("is just the name when the only heading is the document title", () => {
    expect(sourceLabel({ documentPath: "cv.md", headingPath: [CV_TITLE] })).toBe("CV");
  });

  it("hides the document title of an unknown document too", () => {
    const source: ChatSource = {
      documentPath: "README.md",
      headingPath: ["Ask my portfolio", "Setup"],
    };

    expect(sourceLabel(source)).toBe("README.md › Setup");
  });

  it("keeps Polish characters", () => {
    const source: ChatSource = {
      documentPath: "about.md",
      headingPath: ["O mnie", "Doświadczenie", "Łódź – zespół żółwi"],
    };

    expect(sourceLabel(source)).toBe("About me › Doświadczenie › Łódź – zespół żółwi");
  });

  it.each(["old-cv.md", "CV.md", "docs/cv.md", "About.md"])(
    "shows %s as it is, because only the exact path is renamed",
    (documentPath) => {
      expect(sourceLabel({ documentPath, headingPath: [] })).toBe(documentPath);
    },
  );
});

describe("groupCitations", () => {
  const TITLE = "Jane Doe — Senior Software Engineer";
  const ACME: ChatSource = {
    documentPath: "cv.md",
    headingPath: [TITLE, "Work experience", "Acme"],
  };
  const GLOBEX: ChatSource = {
    documentPath: "cv.md",
    headingPath: [TITLE, "Work experience", "Globex"],
  };
  const README: ChatSource = { documentPath: "README.md", headingPath: ["Ask my portfolio"] };

  function cite(source: ChatSource, citedText: string): Citation {
    return { source, citedText };
  }

  it("returns an empty list for no citations", () => {
    expect(groupCitations([])).toEqual([]);
  });

  it("makes one group with the label and quote of a single citation", () => {
    const groups = groupCitations([cite(ACME, "Led the payments team at Acme.")]);

    expect(groups).toEqual<SourceQuotes[]>([
      {
        source: ACME,
        label: "CV › Work experience › Acme",
        quotes: ["Led the payments team at Acme."],
      },
    ]);
  });

  it("puts quotes from the same source into one group in order", () => {
    const citations = [cite(ACME, "Led the payments team."), cite(ACME, "Cut latency by 40%.")];

    expect(groupCitations(citations)).toEqual<SourceQuotes[]>([
      {
        source: ACME,
        label: "CV › Work experience › Acme",
        quotes: ["Led the payments team.", "Cut latency by 40%."],
      },
    ]);
  });

  it("treats an equal source object as the same source", () => {
    const copy: ChatSource = { documentPath: "cv.md", headingPath: [...ACME.headingPath] };

    const groups = groupCitations([cite(ACME, "First."), cite(copy, "Second.")]);

    expect(groups).toHaveLength(1);
    expect(groups[0]?.quotes).toEqual(["First.", "Second."]);
  });

  it("orders groups by the first appearance of their source", () => {
    const citations = [
      cite(README, "Setup takes one command."),
      cite(ACME, "Led the payments team."),
      cite(README, "Uses pgvector."),
      cite(GLOBEX, "Built the search service."),
    ];

    const groups = groupCitations(citations);

    expect(groups.map((group) => group.source)).toEqual([README, ACME, GLOBEX]);
    expect(groups[0]?.quotes).toEqual(["Setup takes one command.", "Uses pgvector."]);
  });

  it("uses the source object of the first citation for the group", () => {
    const later: ChatSource = { documentPath: "cv.md", headingPath: [...ACME.headingPath] };

    const [group] = groupCitations([cite(ACME, "First."), cite(later, "Second.")]);

    expect(group?.source).toBe(ACME);
  });

  it("treats different headings in the same document as different sources", () => {
    const groups = groupCitations([cite(ACME, "At Acme."), cite(GLOBEX, "At Globex.")]);

    expect(groups.map((group) => group.label)).toEqual([
      "CV › Work experience › Acme",
      "CV › Work experience › Globex",
    ]);
  });

  it("treats the same headings in different documents as different sources", () => {
    const about: ChatSource = { documentPath: "about.md", headingPath: [...ACME.headingPath] };

    const groups = groupCitations([cite(ACME, "In the CV."), cite(about, "In about me.")]);

    expect(groups.map((group) => group.source)).toEqual([ACME, about]);
  });

  it("compares headings as a list, not as joined text", () => {
    const split: ChatSource = { documentPath: "cv.md", headingPath: ["a", "b"] };
    const joined: ChatSource = { documentPath: "cv.md", headingPath: ["a › b"] };

    const groups = groupCitations([cite(split, "Split."), cite(joined, "Joined.")]);

    expect(groups).toHaveLength(2);
  });

  it("labels each group with sourceLabel", () => {
    const groups = groupCitations([cite(README, "Uses pgvector."), cite(GLOBEX, "Search.")]);

    expect(groups.map((group) => group.label)).toEqual([sourceLabel(README), sourceLabel(GLOBEX)]);
  });

  it("trims whitespace around quotes", () => {
    const [group] = groupCitations([cite(ACME, "  \n Led the payments team.\t ")]);

    expect(group?.quotes).toEqual(["Led the payments team."]);
  });

  it("drops repeated quotes of the same source", () => {
    const citations = [
      cite(ACME, "Led the team."),
      cite(ACME, "Cut costs."),
      cite(ACME, "Led the team."),
    ];

    const [group] = groupCitations(citations);

    expect(group?.quotes).toEqual(["Led the team.", "Cut costs."]);
  });

  it("compares quotes after trimming when dropping repeats", () => {
    const citations = [cite(ACME, "Led the team."), cite(ACME, "  Led the team.\n")];

    const [group] = groupCitations(citations);

    expect(group?.quotes).toEqual(["Led the team."]);
  });

  it("keeps the same quote under two different sources", () => {
    const citations = [cite(ACME, "Wrote Python."), cite(GLOBEX, "Wrote Python.")];

    const groups = groupCitations(citations);

    expect(groups.map((group) => group.quotes)).toEqual([["Wrote Python."], ["Wrote Python."]]);
  });

  it("drops empty and whitespace-only quotes", () => {
    const citations = [cite(ACME, ""), cite(ACME, "Led the team."), cite(ACME, "  \n\t ")];

    const [group] = groupCitations(citations);

    expect(group?.quotes).toEqual(["Led the team."]);
  });

  it("keeps a group with no quotes when all its quotes are empty", () => {
    const citations = [cite(README, "  "), cite(ACME, "Led the team."), cite(README, "")];

    expect(groupCitations(citations)).toEqual<SourceQuotes[]>([
      { source: README, label: "README.md", quotes: [] },
      { source: ACME, label: "CV › Work experience › Acme", quotes: ["Led the team."] },
    ]);
  });

  it("keeps Polish characters in quotes and labels", () => {
    const source: ChatSource = {
      documentPath: "about.md",
      headingPath: ["O mnie", "Zainteresowania"],
    };

    const [group] = groupCitations([cite(source, " Lubię żeglować po Śniardwach. ")]);

    expect(group).toEqual<SourceQuotes>({
      source,
      label: "About me › Zainteresowania",
      quotes: ["Lubię żeglować po Śniardwach."],
    });
  });

  it("does not mutate its input", () => {
    const citations = [
      cite(ACME, "  Led the team. "),
      cite(ACME, "Led the team."),
      cite(README, ""),
    ];
    const copy = structuredClone(citations);

    groupCitations(citations);

    expect(citations).toEqual(copy);
  });
});

describe("canRate", () => {
  it.each(["done", "truncated", "refused"] as const)(
    "allows rating a %s answer with a request id",
    (status) => {
      expect(canRate(answer(status, { requestId: "req-1" }))).toBe(true);
    },
  );

  it.each(["streaming", "error", "cancelled"] as const)(
    "does not allow rating a %s answer, even with a request id",
    (status) => {
      expect(canRate(answer(status, { requestId: "req-1" }))).toBe(false);
    },
  );

  it.each(["done", "truncated", "refused"] as const)(
    "does not allow rating a %s answer without a request id",
    (status) => {
      expect(canRate(answer(status, { requestId: null }))).toBe(false);
    },
  );

  it("still allows rating while a rating is being sent or after one failed", () => {
    const sending = answer("done", {
      requestId: "req-1",
      feedback: { rating: null, sending: "up", failed: false },
    });
    const failed = answer("done", {
      requestId: "req-1",
      feedback: { rating: "up", sending: null, failed: true },
    });

    expect(canRate(sending)).toBe(true);
    expect(canRate(failed)).toBe(true);
  });
});

describe("displayedRating", () => {
  function withFeedback(feedback: Feedback): AssistantMessage {
    return answer("done", { requestId: "req-1", feedback });
  }

  it("shows no rating when nothing was rated", () => {
    expect(
      displayedRating(withFeedback({ rating: null, sending: null, failed: false })),
    ).toBeNull();
  });

  it("shows the saved rating", () => {
    expect(displayedRating(withFeedback({ rating: "down", sending: null, failed: false }))).toBe(
      "down",
    );
  });

  it("shows the rating being sent before it is saved", () => {
    expect(displayedRating(withFeedback({ rating: null, sending: "up", failed: false }))).toBe(
      "up",
    );
  });

  it("prefers the rating being sent over the saved one", () => {
    expect(displayedRating(withFeedback({ rating: "up", sending: "down", failed: false }))).toBe(
      "down",
    );
  });

  it("falls back to the saved rating after a change failed", () => {
    expect(displayedRating(withFeedback({ rating: "up", sending: null, failed: true }))).toBe("up");
  });

  it("shows no rating after the first rating failed", () => {
    expect(displayedRating(withFeedback({ rating: null, sending: null, failed: true }))).toBeNull();
  });
});

describe("describeFeedback", () => {
  const FAILED = "Couldn't save your rating. Please try again.";
  const THANKS = "Thanks for the feedback.";

  function withFeedback(feedback: Feedback): AssistantMessage {
    return answer("done", { requestId: "req-1", feedback });
  }

  it("says nothing before the answer is rated", () => {
    expect(
      describeFeedback(withFeedback({ rating: null, sending: null, failed: false })),
    ).toBeNull();
  });

  it("says nothing while the first rating is being sent", () => {
    expect(
      describeFeedback(withFeedback({ rating: null, sending: "up", failed: false })),
    ).toBeNull();
  });

  it("says nothing while a change of a saved rating is being sent", () => {
    expect(
      describeFeedback(withFeedback({ rating: "up", sending: "down", failed: false })),
    ).toBeNull();
  });

  it.each(["up", "down"] as const)("thanks the visitor once %s is saved", (rating) => {
    expect(describeFeedback(withFeedback({ rating, sending: null, failed: false }))).toBe(THANKS);
  });

  it("asks to try again when the first rating failed", () => {
    expect(describeFeedback(withFeedback({ rating: null, sending: null, failed: true }))).toBe(
      FAILED,
    );
  });

  it("asks to try again when a change failed, even with a saved rating", () => {
    expect(describeFeedback(withFeedback({ rating: "up", sending: null, failed: true }))).toBe(
      FAILED,
    );
  });
});
