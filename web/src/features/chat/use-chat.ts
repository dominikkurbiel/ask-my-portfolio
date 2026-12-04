"use client";

import { useCallback, useEffect, useReducer, useRef } from "react";
import { streamChat } from "@/lib/api/chat-stream";
import { chatReducer, initialChatState } from "./chat-reducer";
import { canAsk } from "./describe-chat";

/**
 * The chat's state and its two commands: ask a question, stop the answer.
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
      if (!canAsk(question, state)) return;
      const controller = new AbortController();
      request.current = controller;
      nextId.current += 1;
      dispatch({ type: "asked", id: String(nextId.current), question });
      for await (const event of streamChat(question.trim(), { signal: controller.signal })) {
        dispatch({ type: "received", event });
      }
    },
    [state],
  );

  const stop = useCallback(() => {
    request.current?.abort();
    dispatch({ type: "cancelled" });
  }, []);

  return { state, ask, stop };
}
