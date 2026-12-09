"use client";

import { useGetConversation } from "@/lib/api/generated/admin/admin";
import type { QuestionTrace } from "@/lib/api/generated/model";
import { PageHeader, Panel, Pill, StateMessage } from "../ui";
import {
  chunkLocation,
  describeStatus,
  formatCost,
  formatDateTime,
  formatDuration,
  markCited,
  totalCost,
} from "./describe-conversations";

const BACK = { href: "/admin/conversations", label: "← All conversations" };

/** One conversation, question by question, each with its answer and what led to it. */
export function ConversationView({ id }: { id: string }) {
  const conversation = useGetConversation(id);

  if (conversation.isPending) {
    return (
      <>
        <PageHeader title="Conversation" back={BACK} />
        <Panel>
          <StateMessage kind="loading" title="Loading the conversation…" />
        </Panel>
      </>
    );
  }
  const response = conversation.data;
  if (conversation.isError || response === undefined || response.status !== 200) {
    const missing = response?.status === 404;
    return (
      <>
        <PageHeader title="Conversation" back={BACK} />
        <Panel>
          <StateMessage
            kind="error"
            title={missing ? "This conversation doesn't exist" : "Couldn't load the conversation"}
            hint={
              missing
                ? "It may have been removed. Go back to the list to pick another one."
                : "Check that the API is running, then reload the page."
            }
          />
        </Panel>
      </>
    );
  }

  const { questions, created_at: createdAt } = response.data;
  const cost = totalCost(questions.map((question) => question.cost_usd));

  return (
    <>
      <PageHeader title="Conversation" back={BACK} />
      <Panel>
        <dl className="admin-facts admin-panel__body">
          <div>
            <dt>Started</dt>
            <dd>{formatDateTime(createdAt)}</dd>
          </div>
          <div>
            <dt>Questions</dt>
            <dd>{questions.length}</dd>
          </div>
          <div>
            <dt>Cost</dt>
            <dd>{formatCost(cost)}</dd>
          </div>
        </dl>
      </Panel>
      <ol className="admin-thread">
        {questions.map((question, index) => (
          <Question key={question.id} number={index + 1} question={question} />
        ))}
      </ol>
    </>
  );
}

function Question({ number, question }: { number: number; question: QuestionTrace }) {
  const status = describeStatus(question.status);
  const chunks = markCited(question.retrieved, question.sources);
  const cited = chunks.filter((chunk) => chunk.cited).length;

  return (
    <Panel as="li">
      <div className="admin-panel__body">
        <p className="admin-question__head">
          <span className="admin-question__number">Question {number}</span>
          <span>{formatDateTime(question.created_at)}</span>
          <Pill tone={status.tone}>{status.label}</Pill>
          {question.rating === "up" && <Pill tone="ok">👍 Helpful</Pill>}
          {question.rating === "down" && <Pill tone="warning">👎 Not helpful</Pill>}
        </p>
        {/* Plain text: React escapes it, so nothing a visitor or the model wrote becomes HTML */}
        <p className="admin-question__asked">{question.question}</p>
        {question.answer && <p className="admin-question__answer">{question.answer}</p>}
        {question.error && <p className="admin-question__error">Error: {question.error}</p>}
      </div>

      <details className="admin-trace">
        <summary>
          <span className="admin-trace__label">Trace</span>
          <span>
            {cited} of {chunks.length} chunks cited
          </span>
          <span>{formatCost(question.cost_usd)}</span>
          <span>{formatDuration(question.duration_ms)}</span>
        </summary>
        <dl className="admin-facts admin-trace__facts">
          <div>
            <dt>Model</dt>
            <dd>{question.model}</dd>
          </div>
          <div>
            <dt>Tokens in / out</dt>
            <dd>
              {question.input_tokens} / {question.output_tokens}
              {question.cache_read_input_tokens > 0 &&
                ` (${question.cache_read_input_tokens} from cache)`}
            </dd>
          </div>
          <div>
            <dt>First token</dt>
            <dd>{formatDuration(question.time_to_first_token_ms)}</dd>
          </div>
          <div>
            <dt>Stop reason</dt>
            <dd>{question.stop_reason ?? "-"}</dd>
          </div>
        </dl>
        {chunks.length > 0 ? (
          <div className="admin-table-scroll">
            <table className="admin-table">
              <caption className="visually-hidden">Chunks given to the model</caption>
              <thead>
                <tr>
                  <th scope="col">Chunk</th>
                  <th scope="col" className="admin-table__number">
                    Score
                  </th>
                  <th scope="col">
                    <span className="visually-hidden">Cited</span>
                  </th>
                </tr>
              </thead>
              <tbody>
                {chunks.map((chunk) => (
                  <tr
                    key={chunk.chunk_id}
                    className={chunk.cited ? "admin-table__row--highlight" : undefined}
                  >
                    <td className="admin-table__path">{chunkLocation(chunk)}</td>
                    <td className="admin-table__number">
                      {chunk.pinned ? "Pinned" : chunk.score.toFixed(3)}
                    </td>
                    <td>{chunk.cited && <Pill tone="ok">Cited</Pill>}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <p className="admin-trace__empty">
            No chunks were retrieved: the question stopped before the search.
          </p>
        )}
      </details>
    </Panel>
  );
}
