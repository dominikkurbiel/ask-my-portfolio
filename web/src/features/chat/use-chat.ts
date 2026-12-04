"use client";

import { useCallback, useEffect, useReducer, useRef } from "react";
import { streamChat } from "@/lib/api/chat-stream";
import { sendFeedback } from "@/lib/api/generated";
import { chatReducer, initialChatState, type Rating } from "./chat-reducer";
import { canAsk } from "./describe-chat";

/**
 * The chat's state and its commands: ask a question, stop the answer, rate an answer.
 * Connects the pure reducer to the network; the component only renders what it returns.
 */
export function useChat() {
  const [state, dispatch] = useReducer(chatReducer, initialChatState);
  const request = useRef<AbortController | null>(null);
  const nextId = useRef(0);

  // Leaving the page stops the answer, and with it the model call on the server
  useEffect(() => () => request.current?.abort(), []);

  const ask = useCallback(
    async (question: string) => {
      // request.current, not only the rendered state: two calls before a re-render must not
      // start two paid answers
      if (!canAsk(question, state) || request.current !== null) return;
      const controller = new AbortController();
      request.current = controller;
      nextId.current += 1;
      dispatch({ type: "asked", id: String(nextId.current), question });
      try {
        for await (const event of streamChat(question.trim(), { signal: controller.signal })) {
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

  return { state, ask, stop, rate };
}
