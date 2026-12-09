/**
 * The conversation as a pure reducer: `(state, action) => state`, never mutating its input.
 * Components dispatch actions and render the state; every decision lives here, unit-tested.
 * An action that changes nothing returns the same state object, so React skips the re-render.
 */
import type { ChatEvent, ChatSource } from "@/lib/api/chat-stream";

export type Citation = { source: ChatSource; citedText: string };

export type AnswerStatus = "streaming" | "done" | "truncated" | "refused" | "error" | "cancelled";

export type Rating = "up" | "down";

/**
 * A visitor's rating of one answer. `rating` is what the server confirmed; `sending` is the
 * click on its way, shown at once (optimistic) and dropped if saving fails.
 */
export type Feedback = { rating: Rating | null; sending: Rating | null; failed: boolean };

const NO_FEEDBACK: Feedback = { rating: null, sending: null, failed: false };

// Answers the model gave; errors and cancelled streams have nothing to rate
const RATEABLE: ReadonlySet<AnswerStatus> = new Set(["done", "truncated", "refused"]);

export type UserMessage = { id: string; role: "user"; text: string };

export type AssistantMessage = {
  id: string;
  role: "assistant";
  text: string;
  citations: Citation[];
  sources: ChatSource[];
  status: AnswerStatus;
  errorCode?: string;
  requestId: string | null;
  feedback: Feedback;
};

export type ChatMessage = UserMessage | AssistantMessage;

/**
 * `conversationId`: the server's id for this chat, sent with every next question so the admin
 * panel sees the questions together. null until the server has sent one.
 */
export type ChatState = { messages: ChatMessage[]; conversationId: string | null };

export type ChatAction =
  | { type: "asked"; id: string; question: string }
  | { type: "received"; event: ChatEvent }
  | { type: "cancelled" }
  | { type: "rated"; messageId: string; rating: Rating }
  | { type: "ratingSaved"; messageId: string; rating: Rating }
  | { type: "ratingFailed"; messageId: string; rating: Rating }
  // "New conversation": forget everything, the next question starts a new one
  | { type: "reset" }
  // The chat saved in the browser, read after the first render
  | { type: "restored"; state: ChatState };

export const initialChatState: ChatState = { messages: [], conversationId: null };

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
        ...state,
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
            requestId: null,
            feedback: NO_FEEDBACK,
          },
        ],
      };
    }
    case "received":
      if (action.event.type === "conversation") {
        const { conversationId } = action.event;
        return conversationId === state.conversationId ? state : { ...state, conversationId };
      }
      return updateStreamingAnswer(state, (answer) => applyEvent(answer, action.event));
    case "cancelled":
      return updateStreamingAnswer(state, (answer) => ({ ...answer, status: "cancelled" }));
    case "rated":
      return updateFeedback(state, action.messageId, (answer) => {
        const { feedback } = answer;
        if (answer.requestId === null || !RATEABLE.has(answer.status)) return null;
        // One rating on its way at a time; re-sending the saved one is only a retry
        if (feedback.sending !== null) return null;
        if (feedback.rating === action.rating && !feedback.failed) return null;
        return { ...feedback, sending: action.rating, failed: false };
      });
    case "ratingSaved":
      return updateFeedback(state, action.messageId, ({ feedback }) =>
        // Only the answer to what is being sent counts; anything else is stale
        feedback.sending === action.rating
          ? { rating: action.rating, sending: null, failed: false }
          : null,
      );
    case "ratingFailed":
      return updateFeedback(state, action.messageId, ({ feedback }) =>
        feedback.sending === action.rating ? { ...feedback, sending: null, failed: true } : null,
      );
    case "reset":
      return initialChatState;
    case "restored":
      // Only into an empty chat: a question asked before the restore arrived is never wiped
      return state.messages.length === 0 ? action.state : state;
  }
}

const STATUS_BY_STOP_REASON: Partial<Record<string, AnswerStatus>> = {
  max_tokens: "truncated",
  refusal: "refused",
};

function applyEvent(answer: AssistantMessage, event: ChatEvent): AssistantMessage {
  switch (event.type) {
    case "conversation":
      return answer; // handled by the reducer: it belongs to the chat, not to the answer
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
        requestId: event.requestId,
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
  return { ...state, messages: [...state.messages.slice(0, -1), update(answer)] };
}

/**
 * Change the feedback of the answer with `messageId` (any answer, not only the last one).
 * `update` returns null for "nothing to do": the same state object comes back.
 */
function updateFeedback(
  state: ChatState,
  messageId: string,
  update: (answer: AssistantMessage) => Feedback | null,
): ChatState {
  const index = state.messages.findIndex((message) => message.id === messageId);
  const answer = state.messages[index];
  if (answer?.role !== "assistant") return state;
  const feedback = update(answer);
  if (feedback === null) return state;
  const updated = { ...answer, feedback };
  return {
    ...state,
    messages: state.messages.map((message, i) => (i === index ? updated : message)),
  };
}
