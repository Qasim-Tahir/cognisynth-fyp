import { ChatView } from "@/components/chat/chat-view";
import { PageHeader } from "@/components/ui/page-header";

export const metadata = { title: "Chat" };

export default function ChatPage() {
  return (
    <>
      <PageHeader
        title="Chat"
        description="Ask questions about the selected paper. Answers cite passages you can open, and each cited sentence is checked against its source."
      />
      <ChatView />
    </>
  );
}
