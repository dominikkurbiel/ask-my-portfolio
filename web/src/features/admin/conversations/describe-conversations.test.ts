import { describe, expect, it } from "vitest";
import type { RetrievedChunk } from "@/lib/api/generated/model";
import {
  chunkLocation,
  describeStatus,
  formatCost,
  formatDateTime,
  formatDuration,
  markCited,
  totalCost,
} from "./describe-conversations";

describe("formatCost", () => {
  it.each([
    ["0.00350000", "$0.0035"],
    ["0.00004", "<$0.0001"],
    ["0.12345678", "$0.12"],
    ["1.5", "$1.50"],
  ])("formats %s as %s", (usd, shown) => {
    expect(formatCost(usd)).toBe(shown);
  });

  it.each(["0", "0.00000000", "-1", "abc"])("shows %s as $0", (usd) => {
    expect(formatCost(usd)).toBe("$0");
  });
});

describe("formatDuration", () => {
  it.each([
    [null, "-"],
    [850, "850 ms"],
    [1000, "1.0 s"],
    [12_345, "12.3 s"],
  ])("formats %s as %s", (ms, shown) => {
    expect(formatDuration(ms)).toBe(shown);
  });
});

describe("formatDateTime", () => {
  it("formats an ISO time with day and month", () => {
    expect(formatDateTime("2026-12-07T12:05:00Z")).toMatch(/7 Dec/);
  });

  it("leaves an unreadable value as it is", () => {
    expect(formatDateTime("yesterday")).toBe("yesterday");
  });
});

describe("describeStatus", () => {
  it.each([
    ["ok", "ok"],
    ["truncated", "warning"],
    ["refused", "warning"],
    ["rejected", "warning"],
    ["cancelled", "muted"],
    ["error", "error"],
  ])("gives %s the %s tone", (status, tone) => {
    expect(describeStatus(status).tone).toBe(tone);
  });

  it("shows an unknown status as it is", () => {
    expect(describeStatus("new_status")).toEqual({ label: "new_status", tone: "muted" });
  });
});

describe("markCited", () => {
  const chunk = (id: number): RetrievedChunk => ({
    chunk_id: id,
    document_path: "cv.md",
    heading_path: ["Experience"],
    score: 0.8,
  });

  it("marks the retrieved chunks the answer cited, keeping their order", () => {
    const traced = markCited(
      [chunk(3), chunk(1), chunk(2)],
      [{ chunk_id: 1, document_path: "cv.md", heading_path: [] }],
    );

    expect(traced.map((c) => [c.chunk_id, c.cited])).toEqual([
      [3, false],
      [1, true],
      [2, false],
    ]);
  });

  it("marks nothing when the answer cited nothing", () => {
    expect(markCited([chunk(1)], []).every((c) => !c.cited)).toBe(true);
  });
});

describe("chunkLocation", () => {
  it("joins the document and its headings", () => {
    expect(chunkLocation({ document_path: "cv.md", heading_path: ["Jane Doe", "Skills"] })).toBe(
      "cv.md › Jane Doe › Skills",
    );
  });
});

describe("totalCost", () => {
  it("adds decimal strings exactly", () => {
    expect(totalCost(["0.1", "0.2"])).toBe("0.30000000");
    expect(totalCost(["0.00000001", "0.00350000", "1"])).toBe("1.00350001");
  });

  it("is zero for no costs", () => {
    expect(totalCost([])).toBe("0.00000000");
  });

  it("ignores a value that isn't a plain decimal", () => {
    expect(totalCost(["abc", "0.5"])).toBe("0.50000000");
  });
});
