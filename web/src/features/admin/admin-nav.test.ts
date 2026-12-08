import { describe, expect, it } from "vitest";
import { activeSection } from "./admin-nav";

describe("activeSection", () => {
  it("marks the dashboard on /admin", () => {
    expect(activeSection("/admin")?.label).toBe("Dashboard");
  });

  it("marks a section on its own page and on the pages below it", () => {
    expect(activeSection("/admin/conversations")?.label).toBe("Conversations");
    expect(activeSection("/admin/conversations/0b6c")?.label).toBe("Conversations");
  });

  it("does not match a path that only starts with the same letters", () => {
    expect(activeSection("/admin/conversationsx")?.label).toBe("Dashboard");
    expect(activeSection("/administrator")).toBeUndefined();
  });
});
