import Link from "next/link";

export default function AdminHomePage() {
  return (
    <>
      <h1>Overview</h1>
      <ul>
        <li>
          <Link href="/admin/conversations">Conversations</Link>: what visitors asked, question by
          question, with each answer&apos;s trace, cost and rating.
        </li>
      </ul>
      <p>Costs, evals and settings will appear here next.</p>
    </>
  );
}
