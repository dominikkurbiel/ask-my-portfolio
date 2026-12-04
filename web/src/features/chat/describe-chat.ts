/**
 * What the chat shows, decided in pure functions; the components only render the results.
 */
import type { ChatSource } from "@/lib/api/chat-stream";
import { isStreaming, type AssistantMessage, type ChatState } from "./chat-reducer";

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

export function sourceLabel(source: ChatSource): string {
  return [source.documentPath, ...source.headingPath].join(" › ");
}

/** Sources without repeats, in the order they first appear. */
export function uniqueSources(sources: ChatSource[]): ChatSource[] {
  const seen = new Set<string>();
  return sources.filter((source) => {
    // JSON of the parts as a list: ["a › b"] and ["a", "b"] stay different
    const key = JSON.stringify([source.documentPath, ...source.headingPath]);
    if (seen.has(key)) return false;
    seen.add(key);
    return true;
  });
}
