import type { AdminMe } from "@/lib/api/generated/model";

export type AdminSessionView =
  | { kind: "checking" }
  | { kind: "signed-out" }
  | { kind: "signed-in"; admin: AdminMe }
  | { kind: "unavailable" };

/** What the admin panel shows, from the /api/auth/me query. */
export function describeAdminSession(
  response: { status: number; data: unknown } | undefined,
  { isPending, isError }: { isPending: boolean; isError: boolean },
): AdminSessionView {
  if (isPending) return { kind: "checking" };
  if (isError || !response) return { kind: "unavailable" };
  if (response.status === 200) return { kind: "signed-in", admin: response.data as AdminMe };
  if (response.status === 401) return { kind: "signed-out" };
  // Anything else (a 500, a proxy error page): say so instead of offering a sign-in that won't help
  return { kind: "unavailable" };
}

const SIGN_IN_ERRORS: Record<string, string> = {
  state: "The sign-in expired or was started in another tab. Please try again.",
  github: "GitHub didn't confirm the sign-in. Please try again.",
  forbidden: "This GitHub account has no access to the admin panel.",
  unavailable: "Sign-in isn't configured on this server.",
};

/**
 * The message for the `sign_in_error` the API redirects back with, or null for none.
 * Only known codes map to text: anything typed into the URL is never shown as is.
 */
export function describeSignInError(code: string | null): string | null {
  if (!code) return null;
  return Object.hasOwn(SIGN_IN_ERRORS, code)
    ? (SIGN_IN_ERRORS[code] ?? null)
    : "Sign-in failed. Please try again.";
}

/** The API's sign-in URL, asking to come back to the page the admin wanted. */
export function signInUrl(returnTo: string): string {
  // The API checks `next` again (only /admin paths); this only builds the link
  return `/api/auth/github/login?next=${encodeURIComponent(returnTo)}`;
}
