"use client";

import { useCallback, useEffect, useReducer, useRef } from "react";
import { streamChat } from "@/lib/api/chat-stream";
import { sendFeedback } from "@/lib/api/generated";
import { chatReducer, initialChatState, type ChatState, type Rating } from "./chat-reducer";
import { CHAT_STORAGE_KEY, restoreChat, serializeChat } from "./chat-storage";
import { canAsk } from "./describe-chat";

// localStorage can throw (storage disabled, private mode, quota): the chat then simply isn't
// kept across reloads, it never breaks
function readSaved(): string | null {
  try {
    return window.localStorage.getItem(CHAT_STORAGE_KEY);
  } catch {
    return null;
  }
}

function save(state: ChatState) {
  try {
    window.localStorage.setItem(CHAT_STORAGE_KEY, serializeChat(state, Date.now()));
  } catch {
    // not kept, see above
  }
}

function forgetSaved() {
  try {
    window.localStorage.removeItem(CHAT_STORAGE_KEY);
  } catch {
    // nothing to forget
  }
}

/**
 * The chat's state and its commands: ask a question, stop the answer, rate an answer, start a
 * new conversation. The chat is kept in localStorage, so a reload shows it again.
 * Connects the pure reducer to the network; the component only renders what it returns.
 */
export function useChat() {
  const [state, dispatch] = useReducer(chatReducer, initialChatState);
  const request = useRef<AbortController | null>(null);

  // Leaving the page stops the answer, and with it the model call on the server
  useEffect(() => () => request.current?.abort(), []);

  // After the first render, not in useReducer's initialiser: the server renders an empty chat
  // (it has no localStorage), and the browser's first render must match it (hydration)
  useEffect(() => {
    dispatch({ type: "restored", state: restoreChat(readSaved(), Date.now()) });
  }, []);

  // Every change is saved, so the 24 hours count from the last activity. The empty initial
  // state is never written: that would wipe the saved chat before it is restored.
  useEffect(() => {
    if (state !== initialChatState) save(state);
  }, [state]);

  const ask = useCallback(
    async (question: string) => {
      // request.current, not only the rendered state: two calls before a re-render must not
      // start two paid answers
      if (!canAsk(question, state) || request.current !== null) return;
      const controller = new AbortController();
      request.current = controller;
      // A random id, not a counter: a counter starts again at 0 after a reload and repeats the
      // ids of the restored messages, so a rating would land on an old answer
      dispatch({ type: "asked", id: crypto.randomUUID(), question });
      try {
        const options = { signal: controller.signal, conversationId: state.conversationId };
        for await (const event of streamChat(question.trim(), options)) {
          // Stopped by the visitor: a late event must not reach the next answer
          if (controller.signal.aborted) break;
          dispatch({ type: "received", event });
        }
      } finally {
        if (request.current === controller) request.current = null;
      }
    },
    [state],
  );

  const stop = useCallback(() => {
    request.current?.abort();
    request.current = null;
    dispatch({ type: "cancelled" });
  }, []);

  // The reducer decides whether a click counts (see "rated"); the effect below sends what
  // it accepted. So the rules live in one place and a click the reducer ignores sends nothing.
  const rate = useCallback((messageId: string, rating: Rating) => {
    dispatch({ type: "rated", messageId, rating });
  }, []);

  const inFlight = useRef(new Set<string>());
  useEffect(() => {
    for (const message of state.messages) {
      if (message.role !== "assistant") continue;
      const { requestId, feedback } = message;
      const rating = feedback.sending;
      const key = `${message.id}:${rating}`;
      if (rating === null || requestId === null || inFlight.current.has(key)) continue;
      inFlight.current.add(key);
      sendFeedback({ request_id: requestId, rating })
        .then(({ status }) => status === 204)
        .catch(() => false)
        .then((saved) => {
          inFlight.current.delete(key);
          dispatch({ type: saved ? "ratingSaved" : "ratingFailed", messageId: message.id, rating });
        });
    }
  }, [state.messages]);

  const startOver = useCallback(() => {
    request.current?.abort();
    request.current = null;
    forgetSaved();
    dispatch({ type: "reset" });
  }, []);

  return { state, ask, stop, rate, startOver };
}
