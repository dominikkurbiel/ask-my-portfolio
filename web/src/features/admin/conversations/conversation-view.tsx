"use client";

import Link from "next/link";
import { useGetConversation } from "@/lib/api/generated/admin/admin";
import type { QuestionTrace } from "@/lib/api/generated/model";
import {
  chunkLocation,
  describeStatus,
  formatCost,
  formatDateTime,
  formatDuration,
  markCited,
  totalCost,
} from "./describe-conversations";

/** One conversation, question by question, each with its answer and what led to it. */
export function ConversationView({ id }: { id: string }) {
  const conversation = useGetConversation(id);

  if (conversation.isPending) return <p role="status">Loading the conversation…</p>;
  const response = conversation.data;
  if (conversation.isError || response === undefined) {
    return (
      <p className="admin-error" role="alert">
        Couldn&apos;t load the conversation.
      </p>
    );
  }
  if (response.status !== 200) {
    return <p role="alert">This conversation doesn&apos;t exist.</p>;
  }

  const { questions, created_at: createdAt } = response.data;
  const cost = totalCost(questions.map((question) => question.cost_usd));

  return (
    <>
      <p className="admin-back">
        <Link href="/admin/conversations">← All conversations</Link>
      </p>
      <h1>Conversation</h1>
      <p className="admin-summary">
        Started {formatDateTime(createdAt)} · {questions.length}{" "}
        {questions.length === 1 ? "question" : "questions"} · {formatCost(cost)}
      </p>
      <ol className="admin-thread">
        {questions.map((question) => (
          <Question key={question.id} question={question} />
        ))}
      </ol>
    </>
  );
}

function Question({ question }: { question: QuestionTrace }) {
  const status = describeStatus(question.status);
  const chunks = markCited(question.retrieved, question.sources);

  return (
    <li className="admin-question">
      <p className="admin-question__meta">
        <span>{formatDateTime(question.created_at)}</span>
        <span className={`admin-badge admin-badge--${status.tone}`}>{status.label}</span>
        {question.rating === "up" && <span className="admin-badge admin-badge--ok">👍</span>}
        {question.rating === "down" && <span className="admin-badge admin-badge--warning">👎</span>}
      </p>
      {/* Plain text: React escapes it, so nothing a visitor or the model wrote becomes HTML */}
      <p className="admin-question__asked">{question.question}</p>
      {question.answer && <p className="admin-question__answer">{question.answer}</p>}
      {question.error && <p className="admin-question__error">Error: {question.error}</p>}

      <details className="admin-trace">
        <summary>
          Trace · {chunks.filter((chunk) => chunk.cited).length} of {chunks.length} retrieved chunks
          cited · {formatCost(question.cost_usd)} · {formatDuration(question.duration_ms)}
        </summary>
        <dl className="admin-trace__numbers">
          <dt>Model</dt>
          <dd>{question.model}</dd>
          <dt>Tokens in / out</dt>
          <dd>
            {question.input_tokens} / {question.output_tokens}
            {question.cache_read_input_tokens > 0 &&
              ` (${question.cache_read_input_tokens} from cache)`}
          </dd>
          <dt>First token</dt>
          <dd>{formatDuration(question.time_to_first_token_ms)}</dd>
          <dt>Stop reason</dt>
          <dd>{question.stop_reason ?? "-"}</dd>
        </dl>
        {chunks.length > 0 ? (
          <table className="admin-table admin-table--compact">
            <caption className="visually-hidden">Chunks given to the model</caption>
            <thead>
              <tr>
                <th scope="col" className="admin-table__number">
                  Score
                </th>
                <th scope="col">Chunk</th>
                <th scope="col">Cited</th>
              </tr>
            </thead>
            <tbody>
              {chunks.map((chunk) => (
                <tr key={chunk.chunk_id} className={chunk.cited ? "admin-table__row--cited" : ""}>
                  <td className="admin-table__number">
                    {chunk.pinned ? "pinned" : chunk.score.toFixed(3)}
                  </td>
                  <td className="admin-table__path">{chunkLocation(chunk)}</td>
                  <td>{chunk.cited ? "yes" : ""}</td>
                </tr>
              ))}
            </tbody>
          </table>
        ) : (
          <p>No chunks were retrieved (the question stopped before the search).</p>
        )}
      </details>
    </li>
  );
}
