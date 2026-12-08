"use client";

import { useInfiniteQuery } from "@tanstack/react-query";
import Link from "next/link";
import { getListConversationsQueryKey, listConversations } from "@/lib/api/generated/admin/admin";
import type { ConversationPage } from "@/lib/api/generated/model";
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

  if (conversations.isPending) return <p role="status">Loading conversations…</p>;
  if (conversations.isError) {
    return (
      <p className="admin-error" role="alert">
        Couldn&apos;t load the conversations.
      </p>
    );
  }

  const items = conversations.data.pages.flatMap((page) => page.items);
  if (items.length === 0) return <p>No conversations yet.</p>;

  return (
    <>
      <table className="admin-table">
        <thead>
          <tr>
            <th scope="col">Started</th>
            <th scope="col">First question</th>
            <th scope="col" className="admin-table__number">
              Questions
            </th>
            <th scope="col" className="admin-table__number">
              Cost
            </th>
            <th scope="col">Feedback</th>
          </tr>
        </thead>
        <tbody>
          {items.map((conversation) => (
            <tr key={conversation.id}>
              <td className="admin-table__time">{formatDateTime(conversation.created_at)}</td>
              <td>
                <Link href={`/admin/conversations/${conversation.id}`}>
                  {conversation.first_question || "(no question recorded)"}
                </Link>
              </td>
              <td className="admin-table__number">{conversation.question_count}</td>
              <td className="admin-table__number">{formatCost(conversation.cost_usd)}</td>
              <td>
                {conversation.has_negative_feedback && (
                  <span className="admin-badge admin-badge--warning">👎 to review</span>
                )}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      {conversations.hasNextPage && (
        <button
          type="button"
          className="admin-more"
          onClick={() => void conversations.fetchNextPage()}
          disabled={conversations.isFetchingNextPage}
        >
          {conversations.isFetchingNextPage ? "Loading…" : "Show more"}
        </button>
      )}
    </>
  );
}
