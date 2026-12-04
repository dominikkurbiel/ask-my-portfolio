import { Chat } from "@/features/chat/chat";
import { ApiStatus } from "@/features/status/api-status";

export default function HomePage() {
  return (
    <main className="home">
      <header className="home__header">
        <h1>Ask my portfolio</h1>
        <p>
          An assistant that answers from my CV, notes and code, and shows where each answer comes
          from.
        </p>
      </header>
      <Chat />
      <footer className="home__footer">
        <ApiStatus />
      </footer>
    </main>
  );
}
