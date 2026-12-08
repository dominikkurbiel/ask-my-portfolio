import { ConversationList } from "@/features/admin/conversations/conversation-list";
import { PageHeader } from "@/features/admin/ui";

export default function ConversationsPage() {
  return (
    <>
      <PageHeader
        title="Conversations"
        description="What visitors asked, newest first. Open one to read it question by question."
      />
      <ConversationList />
    </>
  );
}
