"use client";

import { useEffect, useId, useRef, useState, type FormEvent, type KeyboardEvent } from "react";
import { isStreaming, type AssistantMessage, type ChatMessage, type Rating } from "./chat-reducer";
import {
  MAX_QUESTION_CHARS,
  canAsk,
  canRate,
  describeAnswer,
  describeFeedback,
  displayedRating,
  groupCitations,
} from "./describe-chat";
import { useChat } from "./use-chat";

const SUGGESTED_QUESTIONS = [
  "What projects are in this portfolio?",
  "Which technologies come up most often?",
  "Any experience with real-time features?",
];

/** The whole chat: the conversation and the question box. Fills the height of its parent. */
export function Chat() {
  const { state, ask, stop, rate, startOver } = useChat();
  const [question, setQuestion] = useState("");
  const streaming = isStreaming(state);

  function send(text: string) {
    if (!canAsk(text, state)) return;
    setQuestion("");
    void ask(text);
  }

  return (
    <section className="chat" aria-label="Chat with the portfolio assistant">
      {state.messages.length > 0 && (
        <div className="chat__toolbar">
          {/* Kept on this device for 24 hours; this clears it at once */}
          <button type="button" className="chat__new" onClick={startOver}>
            New conversation
          </button>
        </div>
      )}
      {state.messages.length === 0 ? (
        <Suggestions onPick={send} />
      ) : (
        <Conversation messages={state.messages} busy={streaming} onRate={rate} />
      )}
      <Composer
        question={question}
        onChange={setQuestion}
        onSend={() => send(question)}
        onStop={stop}
        streaming={streaming}
        canSend={canAsk(question, state)}
      />
    </section>
  );
}

function Suggestions({ onPick }: { onPick: (question: string) => void }) {
  return (
    <div className="chat__empty">
      <p>Ask about experience, projects or skills. Every answer cites its sources.</p>
      <ul className="chat__suggestions">
        {SUGGESTED_QUESTIONS.map((suggestion) => (
          <li key={suggestion}>
            <button type="button" onClick={() => onPick(suggestion)}>
              {suggestion}
            </button>
          </li>
        ))}
      </ul>
    </div>
  );
}

type ConversationProps = {
  messages: ChatMessage[];
  busy: boolean;
  onRate: (messageId: string, rating: Rating) => void;
};

function Conversation({ messages, busy, onRate }: ConversationProps) {
  const log = useRef<HTMLDivElement>(null);
  const last = messages.at(-1);

  // Follow the answer as it grows, unless the visitor scrolled up to read something
  useEffect(() => {
    const element = log.current;
    if (!element) return;
    const nearBottom = element.scrollHeight - element.scrollTop - element.clientHeight < 120;
    if (nearBottom) element.scrollTop = element.scrollHeight;
  }, [last]);

  return (
    // aria-busy: screen readers wait for the finished answer instead of reading every chunk.
    // role="log" on a wrapper: on the <ol> itself it would hide the list from screen readers.
    <div className="chat__log" ref={log} role="log" aria-live="polite" aria-busy={busy}>
      <ol className="chat__messages">
        {messages.map((message) =>
          message.role === "user" ? (
            <li key={message.id} className="chat__question">
              {message.text}
            </li>
          ) : (
            <Answer key={message.id} message={message} onRate={onRate} />
          ),
        )}
      </ol>
    </div>
  );
}

type AnswerProps = {
  message: AssistantMessage;
  onRate: (messageId: string, rating: Rating) => void;
};

function Answer({ message, onRate }: AnswerProps) {
  const { notice, tone } = describeAnswer(message);
  const sources = groupCitations(message.citations);

  return (
    <li className="chat__answer">
      {/* Plain text on purpose: React escapes it, so model output can never become HTML,
          links or images. Line breaks are kept by CSS (white-space: pre-wrap). */}
      {message.text && <p className="chat__text">{message.text}</p>}
      {notice && <p className={`chat__notice chat__notice--${tone}`}>{notice}</p>}
      {sources.length > 0 && (
        <div className="chat__sources">
          <p className="chat__sources-title">Sources</p>
          <ul>
            {sources.map(({ label, quotes }) => (
              <li key={label}>
                {quotes.length > 0 ? (
                  // <details>: a native disclosure, keyboard and screen-reader friendly for free
                  <details className="chat__source">
                    <summary>{label}</summary>
                    {quotes.map((quote) => (
                      <blockquote key={quote} className="chat__quote">
                        {quote}
                      </blockquote>
                    ))}
                  </details>
                ) : (
                  <span className="chat__source">{label}</span>
                )}
              </li>
            ))}
          </ul>
        </div>
      )}
      {canRate(message) && (
        <Feedback message={message} onRate={(rating) => onRate(message.id, rating)} />
      )}
    </li>
  );
}

const RATING_BUTTONS: { rating: Rating; icon: string; label: string }[] = [
  { rating: "up", icon: "👍", label: "Helpful answer" },
  { rating: "down", icon: "👎", label: "Unhelpful answer" },
];

type FeedbackProps = { message: AssistantMessage; onRate: (rating: Rating) => void };

function Feedback({ message, onRate }: FeedbackProps) {
  const pressed = displayedRating(message);
  const status = describeFeedback(message);

  return (
    <div className="chat__feedback">
      {RATING_BUTTONS.map(({ rating, icon, label }) => (
        // aria-pressed: a toggle button, announced as "pressed" by screen readers
        <button
          key={rating}
          type="button"
          className="chat__rate"
          aria-label={label}
          aria-pressed={pressed === rating}
          onClick={() => onRate(rating)}
        >
          <span aria-hidden="true">{icon}</span>
        </button>
      ))}
      {/* role="status": the thanks or the error is announced without moving focus */}
      <span
        role="status"
        className={message.feedback.failed ? "chat__feedback-status--error" : undefined}
      >
        {status}
      </span>
    </div>
  );
}

type ComposerProps = {
  question: string;
  onChange: (question: string) => void;
  onSend: () => void;
  onStop: () => void;
  streaming: boolean;
  canSend: boolean;
};

function Composer({ question, onChange, onSend, onStop, streaming, canSend }: ComposerProps) {
  const inputId = useId();
  const length = question.trim().length;
  const nearLimit = length > MAX_QUESTION_CHARS * 0.8;

  function submit(event: FormEvent) {
    event.preventDefault();
    onSend();
  }

  // Enter sends, Shift+Enter adds a new line (and nothing sends while an IME is composing)
  function onKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault();
      onSend();
    }
  }

  return (
    <form className="chat__composer" onSubmit={submit}>
      <label className="visually-hidden" htmlFor={inputId}>
        Your question
      </label>
      <textarea
        id={inputId}
        value={question}
        onChange={(event) => onChange(event.target.value)}
        onKeyDown={onKeyDown}
        placeholder="Ask a question…"
        rows={2}
        maxLength={MAX_QUESTION_CHARS + 100}
      />
      <div className="chat__actions">
        <p className="chat__privacy">
          Questions are stored anonymously, with e-mails and phone numbers removed.
        </p>
        {nearLimit && (
          <p className="chat__counter" aria-live="polite">
            {length}/{MAX_QUESTION_CHARS}
          </p>
        )}
        {/* One button that changes role, not two swapped: a keyboard user on Stop keeps their
            focus when the answer ends. aria-disabled, not disabled: a disabled button would
            drop the focus too (sending an empty question is ignored anyway). */}
        <button
          type={streaming ? "button" : "submit"}
          className="chat__button"
          onClick={streaming ? onStop : undefined}
          aria-disabled={!streaming && !canSend}
        >
          {streaming ? "Stop" : "Ask"}
        </button>
      </div>
    </form>
  );
}
