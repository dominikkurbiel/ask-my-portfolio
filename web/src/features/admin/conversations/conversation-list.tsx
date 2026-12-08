"use client";

import { useInfiniteQuery } from "@tanstack/react-query";
import Link from "next/link";
import { getListConversationsQueryKey, listConversations } from "@/lib/api/generated/admin/admin";
import type { ConversationPage } from "@/lib/api/generated/model";
import { Panel, Pill, StateMessage } from "../ui";
import { formatCost, formatDateTime } from "./describe-conversations";

const PAGE_SIZE = 25;

/** Visitors' conversations, newest first; "Show more" loads the next page (keyset cursor). */
export function ConversationList() {
  // useInfiniteQuery, not the generated useQuery: pages are chained by the cursor each one
  // returns. The generated fetcher still does the request, typed from the OpenAPI schema.
  const conversations = useInfiniteQuery({
    queryKey: getListConversationsQueryKey({ limit: PAGE_SIZE }),
    initialPageParam: null as string | null,
    queryFn: async ({ pageParam, signal }): Promise<ConversationPage> => {
      const response = await listConversations(
        pageParam === null ? { limit: PAGE_SIZE } : { limit: PAGE_SIZE, cursor: pageParam },
        { signal },
      );
      if (response.status !== 200) throw new Error(`HTTP ${response.status}`);
      return response.data;
    },
    getNextPageParam: (page) => page.next_cursor,
  });

  if (conversations.isPending) {
    return (
      <Panel>
        <StateMessage kind="loading" title="Loading conversations…" />
      </Panel>
    );
  }
  if (conversations.isError) {
    return (
      <Panel>
        <StateMessage
          kind="error"
          title="Couldn't load the conversations"
          hint="Check that the API is running, then reload the page."
        />
      </Panel>
    );
  }

  const items = conversations.data.pages.flatMap((page) => page.items);
  if (items.length === 0) {
    return (
      <Panel>
        <StateMessage
          kind="empty"
          title="No conversations yet"
          hint="They appear here as soon as someone asks the assistant a question."
        />
      </Panel>
    );
  }

  return (
    <Panel
      footer={
        conversations.hasNextPage && (
          <button
            type="button"
            className="admin-button"
            onClick={() => void conversations.fetchNextPage()}
            disabled={conversations.isFetchingNextPage}
          >
            {conversations.isFetchingNextPage ? "Loading…" : "Show more"}
          </button>
        )
      }
    >
      <div className="admin-table-scroll">
        <table className="admin-table admin-table--rows">
          <thead>
            <tr>
              <th scope="col">First question</th>
              <th scope="col">Started</th>
              <th scope="col" className="admin-table__number">
                Questions
              </th>
              <th scope="col" className="admin-table__number">
                Cost
              </th>
              <th scope="col">
                <span className="visually-hidden">Feedback</span>
              </th>
            </tr>
          </thead>
          <tbody>
            {items.map((conversation) => (
              <tr key={conversation.id}>
                <td>
                  <Link className="admin-row-link" href={`/admin/conversations/${conversation.id}`}>
                    {conversation.first_question || "(no question recorded)"}
                  </Link>
                </td>
                <td className="admin-table__muted">{formatDateTime(conversation.created_at)}</td>
                <td className="admin-table__number">{conversation.question_count}</td>
                <td className="admin-table__number">{formatCost(conversation.cost_usd)}</td>
                <td>
                  {conversation.has_negative_feedback && <Pill tone="warning">👎 To review</Pill>}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Panel>
  );
}
