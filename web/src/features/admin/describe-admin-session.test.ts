import { describe, expect, it } from "vitest";
import type { AdminMe } from "@/lib/api/generated/model";
import {
  describeAdminSession,
  describeSignInError,
  endsAdminSession,
  signInUrl,
} from "./describe-admin-session";

const ADMIN: AdminMe = {
  login: "jane-doe",
  github_user_id: 1234,
  session_expires_at: "2026-12-14T12:00:00Z",
};
const SETTLED = { isPending: false, isError: false };

describe("describeAdminSession", () => {
  it("is checking while the request runs", () => {
    expect(describeAdminSession(undefined, { isPending: true, isError: false })).toEqual({
      kind: "checking",
    });
  });

  it("shows the admin when the API knows the session", () => {
    expect(describeAdminSession({ status: 200, data: ADMIN }, SETTLED)).toEqual({
      kind: "signed-in",
      admin: ADMIN,
    });
  });

  it("asks to sign in on 401", () => {
    expect(describeAdminSession({ status: 401, data: {} }, SETTLED)).toEqual({
      kind: "signed-out",
    });
  });

  it.each([500, 502, 404])("is unavailable on an unexpected %i", (status) => {
    expect(describeAdminSession({ status, data: {} }, SETTLED)).toEqual({ kind: "unavailable" });
  });

  it("is unavailable when the request fails", () => {
    expect(describeAdminSession(undefined, { isPending: false, isError: true })).toEqual({
      kind: "unavailable",
    });
  });
});

describe("describeSignInError", () => {
  it.each([null, ""])("shows nothing without an error (%j)", (code) => {
    expect(describeSignInError(code)).toBeNull();
  });

  it.each(["state", "github", "forbidden", "unavailable"])("explains %s", (code) => {
    expect(describeSignInError(code)).toEqual(expect.any(String));
  });

  it("says access is refused for an account outside the allowlist", () => {
    expect(describeSignInError("forbidden")).toMatch(/no access/);
  });

  it.each(["<script>alert(1)</script>", "Your account was hacked, call +48...", "toString"])(
    "never echoes an unknown code (%s)",
    (code) => {
      const message = describeSignInError(code);
      expect(message).toBe("Sign-in failed. Please try again.");
    },
  );
});

describe("signInUrl", () => {
  it("asks the API to come back to the current page", () => {
    expect(signInUrl("/admin/costs?days=7")).toBe(
      "/api/auth/github/login?next=%2Fadmin%2Fcosts%3Fdays%3D7",
    );
  });
});

describe("endsAdminSession", () => {
  it("is true for a 401 from an admin endpoint: the session expired or was revoked", () => {
    expect(endsAdminSession(["/api/admin/dashboard", { days: 30 }], { status: 401 })).toBe(true);
    expect(endsAdminSession(["/api/admin/settings"], { status: 401 })).toBe(true);
  });

  it("is false for other answers and other endpoints", () => {
    expect(endsAdminSession(["/api/admin/dashboard"], { status: 200 })).toBe(false);
    expect(endsAdminSession(["/api/admin/conversations/x"], { status: 404 })).toBe(false);
    // The session check itself: its 401 already shows the sign-in screen
    expect(endsAdminSession(["/api/auth/me"], { status: 401 })).toBe(false);
    expect(endsAdminSession(["/api/administrator"], { status: 401 })).toBe(false);
    expect(endsAdminSession([], undefined)).toBe(false);
    expect(endsAdminSession(["/api/admin/settings"], "401")).toBe(false);
  });
});
