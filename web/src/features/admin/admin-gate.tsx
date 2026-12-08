"use client";

import { useQueryClient } from "@tanstack/react-query";
import Link from "next/link";
import { usePathname, useSearchParams } from "next/navigation";
import {
  getGetCurrentAdminQueryKey,
  useGetCurrentAdmin,
  useSignOut,
} from "@/lib/api/generated/auth/auth";
import { ADMIN_SECTIONS, activeSection } from "./admin-nav";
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
      <p className="admin-session-message" role="status">
        Checking your session…
      </p>
    );
  }
  if (view.kind === "unavailable") {
    return (
      <p className="admin-session-message admin-session-message--error" role="alert">
        The API is unavailable. Try again in a moment.
      </p>
    );
  }
  if (view.kind === "signed-out") return <SignIn />;

  return (
    <div className="admin-shell">
      <Sidebar login={view.admin.login} />
      <main className="admin-main">{children}</main>
    </div>
  );
}

function Sidebar({ login }: { login: string }) {
  const current = activeSection(usePathname());

  return (
    <aside className="admin-sidebar">
      <div className="admin-brand">
        <p className="admin-brand__name">Ask my portfolio</p>
        <p className="admin-brand__role">Admin panel</p>
      </div>
      <nav aria-label="Admin sections" className="admin-nav">
        <ul>
          {ADMIN_SECTIONS.map((section) => (
            <li key={section.href}>
              <Link href={section.href} aria-current={section === current ? "page" : undefined}>
                {section.label}
              </Link>
            </li>
          ))}
        </ul>
      </nav>
      <div className="admin-account">
        <p className="admin-account__login" title={`Signed in as ${login}`}>
          <span className="visually-hidden">Signed in as </span>
          {login}
        </p>
        <SignOutButton />
      </div>
    </aside>
  );
}

function SignIn() {
  const pathname = usePathname();
  const searchParams = useSearchParams();
  const error = describeSignInError(searchParams.get("sign_in_error"));

  return (
    <main className="admin-sign-in">
      <div className="admin-sign-in__card">
        <h1>Admin panel</h1>
        <p>Sign in with the GitHub account that has access.</p>
        {error && (
          <p className="admin-sign-in__error" role="alert">
            {error}
          </p>
        )}
        {/* A plain link, not fetch: the browser itself must go to GitHub and come back */}
        <a className="admin-button admin-button--primary" href={signInUrl(pathname)}>
          Sign in with GitHub
        </a>
      </div>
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
      className="admin-button"
      onClick={() => signOut.mutate()}
      disabled={signOut.isPending}
    >
      {signOut.isPending ? "Signing out…" : "Sign out"}
    </button>
  );
}
