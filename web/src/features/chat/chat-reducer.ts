/**
 * The conversation as a pure reducer: `(state, action) => state`, never mutating its input.
 * Components dispatch actions and render the state; every decision lives here, unit-tested.
 * An action that changes nothing returns the same state object, so React skips the re-render.
 */
import type { ChatEvent, ChatSource } from "@/lib/api/chat-stream";

export type Citation = { source: ChatSource; citedText: string };

export type AnswerStatus = "streaming" | "done" | "truncated" | "refused" | "error" | "cancelled";

export type UserMessage = { id: string; role: "user"; text: string };

export type AssistantMessage = {
  id: string;
  role: "assistant";
  text: string;
  citations: Citation[];
  sources: ChatSource[];
  status: AnswerStatus;
  errorCode?: string;
};

export type ChatMessage = UserMessage | AssistantMessage;

export type ChatState = { messages: ChatMessage[] };

export type ChatAction =
  | { type: "asked"; id: string; question: string }
  | { type: "received"; event: ChatEvent }
  | { type: "cancelled" };

export const initialChatState: ChatState = { messages: [] };

/** True while the latest answer is still arriving. */
export function isStreaming(state: ChatState): boolean {
  return streamingAnswer(state) !== null;
}

export function chatReducer(state: ChatState, action: ChatAction): ChatState {
  switch (action.type) {
    case "asked": {
      const question = action.question.trim();
      if (question === "" || isStreaming(state)) return state;
      return {
        messages: [
          ...state.messages,
          { id: `${action.id}:question`, role: "user", text: question },
          {
            id: `${action.id}:answer`,
            role: "assistant",
            text: "",
            citations: [],
            sources: [],
            status: "streaming",
          },
        ],
      };
    }
    case "received":
      return updateStreamingAnswer(state, (answer) => applyEvent(answer, action.event));
    case "cancelled":
      return updateStreamingAnswer(state, (answer) => ({ ...answer, status: "cancelled" }));
  }
}

const STATUS_BY_STOP_REASON: Partial<Record<string, AnswerStatus>> = {
  max_tokens: "truncated",
  refusal: "refused",
};

function applyEvent(answer: AssistantMessage, event: ChatEvent): AssistantMessage {
  switch (event.type) {
    case "text":
      return { ...answer, text: answer.text + event.text };
    case "citation":
      return {
        ...answer,
        citations: [...answer.citations, { source: event.source, citedText: event.citedText }],
      };
    case "done":
      return {
        ...answer,
        sources: event.sources,
        status: STATUS_BY_STOP_REASON[event.stopReason] ?? "done",
      };
    case "error":
      return { ...answer, status: "error", errorCode: event.code };
  }
}

function streamingAnswer(state: ChatState): AssistantMessage | null {
  const last = state.messages.at(-1);
  return last?.role === "assistant" && last.status === "streaming" ? last : null;
}

/** Replace the streaming answer (always the last message); without one, nothing changes. */
function updateStreamingAnswer(
  state: ChatState,
  update: (answer: AssistantMessage) => AssistantMessage,
): ChatState {
  const answer = streamingAnswer(state);
  if (answer === null) return state;
  return { messages: [...state.messages.slice(0, -1), update(answer)] };
}
