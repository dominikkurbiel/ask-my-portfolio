"use client";

import { keepPreviousData } from "@tanstack/react-query";
import Link from "next/link";
import { useState } from "react";
import { useGetDashboard } from "@/lib/api/generated/admin/admin";
import type { Dashboard as DashboardData } from "@/lib/api/generated/model";
import {
  formatCost,
  formatDateTime,
  formatDuration,
} from "../conversations/describe-conversations";
import { PageHeader, Panel, StateMessage } from "../ui";
import { BudgetMeter } from "./budget-meter";
import { CostChart } from "./cost-chart";
import { DASHBOARD_RANGES, DEFAULT_RANGE, type DashboardRange } from "./describe-dashboard";

/** The admin panel's first page: budget, traffic, spending and what to review next. */
export function Dashboard() {
  const [days, setDays] = useState<DashboardRange>(DEFAULT_RANGE);
  // keepPreviousData: switching the range keeps the old numbers on screen (dimmed) until the
  // new ones arrive, instead of flashing a loading state
  const dashboard = useGetDashboard({ days }, { query: { placeholderData: keepPreviousData } });
  const response = dashboard.data;

  const header = (
    <PageHeader
      title="Dashboard"
      description="Spending, traffic and feedback at a glance."
      actions={<RangePicker value={days} onChange={setDays} />}
    />
  );

  if (dashboard.isPending) {
    return (
      <>
        {header}
        <Panel>
          <StateMessage kind="loading" title="Loading the dashboard…" />
        </Panel>
      </>
    );
  }
  if (dashboard.isError || response === undefined || response.status !== 200) {
    return (
      <>
        {header}
        <Panel>
          <StateMessage
            kind="error"
            title="Couldn't load the dashboard"
            hint="Check that the API is running, then reload the page."
          />
        </Panel>
      </>
    );
  }

  return (
    <>
      {header}
      <div
        className={`admin-dashboard${dashboard.isPlaceholderData ? " admin-dashboard--stale" : ""}`}
        aria-busy={dashboard.isPlaceholderData}
      >
        <BudgetMeter budget={response.data.budget} />
        <Kpis data={response.data} />
        <Panel title={`Spending per day, last ${response.data.days} days`}>
          <div className="admin-panel__body">
            <CostChart entries={response.data.daily_costs} />
          </div>
        </Panel>
        <div className="admin-dashboard__columns">
          <RecentConversations data={response.data} />
          <RecentThumbsDown data={response.data} />
        </div>
      </div>
    </>
  );
}

function RangePicker({
  value,
  onChange,
}: {
  value: DashboardRange;
  onChange: (days: DashboardRange) => void;
}) {
  return (
    <div className="admin-segmented" role="group" aria-label="Time range">
      {DASHBOARD_RANGES.map((days) => (
        <button
          key={days}
          type="button"
          aria-pressed={days === value}
          onClick={() => onChange(days)}
        >
          {days} days
        </button>
      ))}
    </div>
  );
}

function Kpis({ data }: { data: DashboardData }) {
  const { traffic } = data;
  const tiles = [
    { label: "Conversations", value: String(traffic.conversations) },
    { label: "Questions", value: String(traffic.questions) },
    { label: "Rated not helpful", value: String(traffic.negative_feedback) },
    { label: "Median answer time", value: formatDuration(traffic.median_duration_ms) },
  ];

  return (
    <section aria-label={`Visitors in the last ${data.days} days`}>
      <ul className="admin-kpis">
        {tiles.map((tile) => (
          <li key={tile.label} className="admin-panel admin-kpi">
            <p className="admin-kpi__label">{tile.label}</p>
            <p className="admin-kpi__value">{tile.value}</p>
          </li>
        ))}
      </ul>
    </section>
  );
}

function RecentConversations({ data }: { data: DashboardData }) {
  return (
    <Panel
      title="Latest conversations"
      footer={<Link href="/admin/conversations">All conversations</Link>}
    >
      {data.recent_conversations.length === 0 ? (
        <StateMessage
          kind="empty"
          title="No conversations yet"
          hint="They show up here once someone asks the assistant a question."
        />
      ) : (
        <ul className="admin-list">
          {data.recent_conversations.map((conversation) => (
            <li key={conversation.id} className="admin-list__item">
              <Link className="admin-row-link" href={`/admin/conversations/${conversation.id}`}>
                {conversation.first_question || "(no question recorded)"}
              </Link>
              <p className="admin-list__meta">
                <span>{formatDateTime(conversation.created_at)}</span>
                <span>
                  {conversation.question_count}{" "}
                  {conversation.question_count === 1 ? "question" : "questions"}
                </span>
                <span>{formatCost(conversation.cost_usd)}</span>
              </p>
            </li>
          ))}
        </ul>
      )}
    </Panel>
  );
}

function RecentThumbsDown({ data }: { data: DashboardData }) {
  return (
    <Panel title="Latest answers rated not helpful">
      {data.recent_negative_feedback.length === 0 ? (
        <StateMessage
          kind="empty"
          title="No 👎 so far"
          hint="Answers visitors rate as not helpful show up here to review."
        />
      ) : (
        <ul className="admin-list">
          {data.recent_negative_feedback.map((item) => (
            <li key={item.answer_id} className="admin-list__item">
              {item.conversation_id ? (
                <Link
                  className="admin-row-link"
                  href={`/admin/conversations/${item.conversation_id}`}
                >
                  {item.question}
                </Link>
              ) : (
                <p className="admin-list__text">{item.question}</p>
              )}
              <p className="admin-list__meta">
                <span>Rated {formatDateTime(item.rated_at)}</span>
              </p>
            </li>
          ))}
        </ul>
      )}
    </Panel>
  );
}
