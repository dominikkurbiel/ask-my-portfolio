/**
 * What the chat shows, decided in pure functions; the components only render the results.
 */
import type { ChatSource } from "@/lib/api/chat-stream";
import {
  isStreaming,
  type AssistantMessage,
  type ChatState,
  type Citation,
  type Rating,
} from "./chat-reducer";

/** Mirrors the API's guardrail; the API still checks it. */
export const MAX_QUESTION_CHARS = 500;

export function canAsk(question: string, state: ChatState): boolean {
  const trimmed = question.trim();
  return trimmed !== "" && trimmed.length <= MAX_QUESTION_CHARS && !isStreaming(state);
}

export type AnswerTone = "info" | "warning" | "error";

export type AnswerDescription = { notice: string | null; tone: AnswerTone };

const GENERIC_ERROR = "Something went wrong. Please try again.";

// Only codes a visitor can act on get their own message; the rest are internal details
const ERROR_NOTICES: Partial<Record<string, string>> = {
  budget_exceeded: "The assistant has reached its daily limit. Please try again tomorrow.",
  assistant_disabled: "The assistant is offline right now. Please try again later.",
  assistant_unavailable: "The assistant is offline right now. Please try again later.",
  question_too_long: `That question is too long. Please keep it under ${MAX_QUESTION_CHARS} characters.`,
  empty_question: "Please type a question.",
  network_error: "Can't reach the server. Check your connection and try again.",
};

/** The line shown under an answer, if any. */
export function describeAnswer(message: AssistantMessage): AnswerDescription {
  switch (message.status) {
    case "streaming":
      return { notice: message.text === "" ? "Thinking…" : null, tone: "info" };
    case "done":
      return { notice: null, tone: "info" };
    case "truncated":
      return { notice: "The answer was cut short.", tone: "warning" };
    case "refused":
      return { notice: "I can't help with that question.", tone: "warning" };
    case "cancelled":
      return { notice: "Stopped.", tone: "info" };
    case "error":
      return {
        notice: (message.errorCode && ERROR_NOTICES[message.errorCode]) ?? GENERIC_ERROR,
        tone: "error",
      };
  }
}

// Visitors never see the indexed files, so the known ones get a readable name
const DOCUMENT_NAMES: Partial<Record<string, string>> = {
  "cv.md": "CV",
  "about.md": "About me",
};

/**
 * "CV › Profile": the document's name, then the section.
 *
 * The first heading is taken to be the document's title (its H1) and is left out, as the name
 * already says which document it is. A document without an H1 loses its first section here.
 */
export function sourceLabel(source: ChatSource): string {
  const name = DOCUMENT_NAMES[source.documentPath] ?? source.documentPath;
  return [name, ...source.headingPath.slice(1)].join(" › ");
}

// JSON of the parts as a list: ["a › b"] and ["a", "b"] stay different
function sourceKey(source: ChatSource): string {
  return JSON.stringify([source.documentPath, ...source.headingPath]);
}

export type SourceQuotes = { source: ChatSource; label: string; quotes: string[] };

/** The cited texts of an answer, grouped by source, in the order they first appear. */
export function groupCitations(citations: Citation[]): SourceQuotes[] {
  const groups = new Map<string, SourceQuotes>();
  for (const { source, citedText } of citations) {
    const key = sourceKey(source);
    let group = groups.get(key);
    if (group === undefined) {
      group = { source, label: sourceLabel(source), quotes: [] };
      groups.set(key, group);
    }
    const quote = citedText.trim();
    if (quote !== "" && !group.quotes.includes(quote)) group.quotes.push(quote);
  }
  return [...groups.values()];
}

/** Whether the 👍/👎 buttons are shown under an answer. */
export function canRate(message: AssistantMessage): boolean {
  return (
    message.requestId !== null &&
    (message.status === "done" || message.status === "truncated" || message.status === "refused")
  );
}

/** The pressed button: the click on its way, otherwise the saved rating. */
export function displayedRating(message: AssistantMessage): Rating | null {
  return message.feedback.sending ?? message.feedback.rating;
}

/** The line next to the buttons, if any. */
export function describeFeedback(message: AssistantMessage): string | null {
  const { rating, sending, failed } = message.feedback;
  if (failed) return "Couldn't save your rating. Please try again.";
  if (rating !== null && sending === null) return "Thanks for the feedback.";
  return null;
}
