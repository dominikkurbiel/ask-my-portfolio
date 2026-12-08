"use client";

import { useQueryClient } from "@tanstack/react-query";
import Link from "next/link";
import { usePathname, useSearchParams } from "next/navigation";
import {
  getGetCurrentAdminQueryKey,
  useGetCurrentAdmin,
  useSignOut,
} from "@/lib/api/generated/auth/auth";
import { describeAdminSession, describeSignInError, signInUrl } from "./describe-admin-session";

/**
 * Shows the admin pages only to a signed-in admin; everyone else gets the sign-in screen.
 *
 * This is for the UI only. The real protection is on the API: every admin endpoint checks the
 * session itself, so hiding pages here never decides what data anyone can read.
 */
export function AdminGate({ children }: { children: React.ReactNode }) {
  const me = useGetCurrentAdmin({ query: { retry: false, staleTime: 60_000 } });
  const view = describeAdminSession(me.data, { isPending: me.isPending, isError: me.isError });

  if (view.kind === "checking") {
    return (
      <p className="admin-gate__message" role="status">
        Checking your session…
      </p>
    );
  }
  if (view.kind === "unavailable") {
    return (
      <p className="admin-gate__message admin-gate__message--error" role="alert">
        The API is unavailable. Try again in a moment.
      </p>
    );
  }
  if (view.kind === "signed-out") return <SignIn />;

  return (
    <div className="admin">
      <header className="admin__header">
        <p className="admin__title">Ask my portfolio · admin</p>
        <nav aria-label="Admin sections" className="admin__nav">
          <Link href="/admin">Overview</Link>
          <Link href="/admin/conversations">Conversations</Link>
        </nav>
        <p className="admin__user">
          Signed in as <strong>{view.admin.login}</strong>
        </p>
        <SignOutButton />
      </header>
      <main className="admin__main">{children}</main>
    </div>
  );
}

function SignIn() {
  const pathname = usePathname();
  const searchParams = useSearchParams();
  const error = describeSignInError(searchParams.get("sign_in_error"));

  return (
    <main className="admin-gate">
      <h1>Admin panel</h1>
      <p>Sign in with the GitHub account that has access.</p>
      {error && (
        <p className="admin-gate__message admin-gate__message--error" role="alert">
          {error}
        </p>
      )}
      {/* A plain link, not fetch: the browser itself must go to GitHub and come back */}
      <a className="admin-gate__sign-in" href={signInUrl(pathname)}>
        Sign in with GitHub
      </a>
    </main>
  );
}

function SignOutButton() {
  const queryClient = useQueryClient();
  const signOut = useSignOut({
    mutation: {
      // Forget the cached admin (and any admin data): the gate re-checks and shows sign-in
      onSettled: () => queryClient.resetQueries({ queryKey: getGetCurrentAdminQueryKey() }),
    },
  });

  return (
    <button
      type="button"
      className="admin__sign-out"
      onClick={() => signOut.mutate()}
      disabled={signOut.isPending}
    >
      {signOut.isPending ? "Signing out…" : "Sign out"}
    </button>
  );
}
