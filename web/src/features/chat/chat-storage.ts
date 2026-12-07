/**
 * The chat as stored in the browser (localStorage), so a page reload shows the same chat.
 *
 * Pure functions: the caller passes the current time and does the reading and writing, so the
 * rules (expiry, what a reload interrupts) are tested without a browser or a fake clock.
 * What comes back from storage is untrusted (anyone can edit it in DevTools, an older version of
 * the app may have written it): anything that isn't exactly a chat gives an empty one.
 */
import type { ChatSource } from "@/lib/api/chat-stream";
import {
  initialChatState,
  type AnswerStatus,
  type AssistantMessage,
  type ChatMessage,
  type ChatState,
  type Citation,
  type Feedback,
  type Rating,
} from "./chat-reducer";

export const CHAT_STORAGE_KEY = "ask-my-portfolio:chat";
/** A chat is kept for 24 hours after the last question or rating, then starts over. */
export const CHAT_TTL_MS = 24 * 60 * 60 * 1000;
/** Plenty for one visit, far below the ~5 MB localStorage gives a site. */
export const MAX_STORED_MESSAGES = 200;

// Bump when the stored shape changes: older saves are then dropped instead of misread
const VERSION = 1;

type StoredChat = {
  version: number;
  savedAt: number;
  conversationId: string | null;
  messages: ChatMessage[];
};

export function serializeChat(state: ChatState, now: number): string {
  const stored: StoredChat = {
    version: VERSION,
    savedAt: now,
    conversationId: state.conversationId,
    messages: state.messages.slice(-MAX_STORED_MESSAGES).map(afterReload),
  };
  return JSON.stringify(stored);
}

export function restoreChat(raw: string | null, now: number): ChatState {
  if (!raw) return initialChatState;
  let stored: unknown;
  try {
    stored = JSON.parse(raw);
  } catch {
    return initialChatState;
  }
  if (!isObject(stored) || stored.version !== VERSION) return initialChatState;
  const { savedAt, conversationId, messages } = stored;
  if (typeof savedAt !== "number" || !Number.isFinite(savedAt)) return initialChatState;
  // Measured from the last save, i.e. the last activity. A clock set back doesn't expire it.
  if (now - savedAt >= CHAT_TTL_MS) return initialChatState;
  if (conversationId !== null && typeof conversationId !== "string") return initialChatState;
  if (!Array.isArray(messages) || !messages.every(isMessage)) return initialChatState;
  if (messages.length === 0 && conversationId === null) return initialChatState;
  return { conversationId, messages: messages.map(afterReload) };
}

/** What a reload did to a message: it stopped a streaming answer and lost a rating in flight. */
function afterReload(message: ChatMessage): ChatMessage {
  if (message.role === "user") return message;
  const status = message.status === "streaming" ? "cancelled" : message.status;
  const feedback =
    message.feedback.sending === null ? message.feedback : { ...message.feedback, sending: null };
  return status === message.status && feedback === message.feedback
    ? message
    : { ...message, status, feedback };
}

// --- Validation of untrusted JSON --------------------------------------------------------

type Json = Record<string, unknown>;

const STATUSES: ReadonlySet<unknown> = new Set<AnswerStatus>([
  "streaming",
  "done",
  "truncated",
  "refused",
  "error",
  "cancelled",
]);
const RATINGS: ReadonlySet<unknown> = new Set<Rating | null>(["up", "down", null]);

function isObject(value: unknown): value is Json {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isString(value: unknown): value is string {
  return typeof value === "string";
}

function isSource(value: unknown): value is ChatSource {
  return (
    isObject(value) &&
    isString(value.documentPath) &&
    Array.isArray(value.headingPath) &&
    value.headingPath.every(isString)
  );
}

function isCitation(value: unknown): value is Citation {
  return isObject(value) && isSource(value.source) && isString(value.citedText);
}

function isFeedback(value: unknown): value is Feedback {
  return (
    isObject(value) &&
    RATINGS.has(value.rating) &&
    RATINGS.has(value.sending) &&
    typeof value.failed === "boolean"
  );
}

function isAssistantMessage(value: Json): value is AssistantMessage {
  return (
    isString(value.text) &&
    Array.isArray(value.citations) &&
    value.citations.every(isCitation) &&
    Array.isArray(value.sources) &&
    value.sources.every(isSource) &&
    STATUSES.has(value.status) &&
    (value.errorCode === undefined || isString(value.errorCode)) &&
    (value.requestId === null || isString(value.requestId)) &&
    isFeedback(value.feedback)
  );
}

function isMessage(value: unknown): value is ChatMessage {
  if (!isObject(value) || !isString(value.id)) return false;
  if (value.role === "user") return isString(value.text);
  if (value.role === "assistant") return isAssistantMessage(value);
  return false;
}
