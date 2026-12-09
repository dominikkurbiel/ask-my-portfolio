import { describe, expect, it } from "vitest";
import type { BudgetStatus, DailyCostEntry } from "@/lib/api/generated/model";
import {
  describeBudget,
  describeCostChart,
  formatDay,
  formatPercent,
  formatTick,
  niceScale,
} from "./describe-dashboard";

function budget(overrides: Partial<BudgetStatus> = {}): BudgetStatus {
  return {
    spent_today_usd: "0.25",
    daily_budget_usd: "1.00",
    share: "0.25",
    level: "ok",
    enabled: true,
    model: "claude-haiku-5-5",
    ...overrides,
  };
}

function day(date: string, chat = "0", answer = "0", judge = "0"): DailyCostEntry {
  return { day: date, chat_usd: chat, eval_answer_usd: answer, eval_judge_usd: judge };
}

describe("describeBudget", () => {
  it("shows spending against the budget with nothing to warn about", () => {
    expect(describeBudget(budget())).toEqual({
      spent: "$0.25",
      budget: "$1.00",
      percent: "25%",
      fill: 0.25,
      tone: "accent",
      note: null,
    });
  });

  it("warns from the warning level and turns red when the budget is used up", () => {
    const warning = describeBudget(budget({ share: "0.85", level: "warning" }));
    expect(warning.tone).toBe("warning");
    expect(warning.note).toMatch(/most of today's budget/i);

    const exceeded = describeBudget(budget({ share: "1.5", level: "exceeded" }));
    expect(exceeded.tone).toBe("error");
    expect(exceeded.percent).toBe("150%");
    expect(exceeded.fill).toBe(1);
    expect(exceeded.note).toMatch(/refused until midnight UTC/);
  });

  it("explains a zero budget instead of showing a percentage", () => {
    const view = describeBudget(
      budget({ daily_budget_usd: "0", share: null, level: "exceeded", spent_today_usd: "0" }),
    );
    expect(view.percent).toBeNull();
    expect(view.fill).toBe(1);
    expect(view.note).toMatch(/budget is \$0/);
  });

  it("says first that the assistant is switched off", () => {
    const view = describeBudget(budget({ enabled: false, share: "1.2", level: "exceeded" }));
    expect(view.note).toMatch(/switched off/);
  });
});

describe("formatPercent", () => {
  it.each([
    [0, "0%"],
    [0.004, "<1%"],
    [0.25, "25%"],
    [0.999, "99%"],
    [1, "100%"],
    [1.504, "150%"],
  ])("shows %s as %s", (share, expected) => {
    expect(formatPercent(share)).toBe(expected);
  });
});

describe("niceScale", () => {
  it.each([
    [1.53, 2, [0, 0.5, 1, 1.5, 2]],
    [0.3, 0.4, [0, 0.1, 0.2, 0.3, 0.4]],
    [0.0069, 0.008, [0, 0.002, 0.004, 0.006, 0.008]],
    [8, 8, [0, 2, 4, 6, 8]],
    [9, 10, [0, 2.5, 5, 7.5, 10]],
    [4, 4, [0, 1, 2, 3, 4]],
  ])("puts a highest value of %s under an axis up to %s", (highest, max, ticks) => {
    expect(niceScale(highest)).toEqual({ max, ticks });
  });

  it("gives an empty chart a small axis", () => {
    expect(niceScale(0)).toEqual({ max: 0.01, ticks: [0, 0.0025, 0.005, 0.0075, 0.01] });
  });
});

describe("describeCostChart", () => {
  it("stacks each day's origins and scales the axis to the most expensive day", () => {
    const chart = describeCostChart([
      day("2026-12-06", "0.0015", "0.0186", "0.2716"),
      day("2026-12-07", "0", "0.2988", "1.5301"),
      day("2026-12-08", "0.0014"),
    ]);

    expect(chart.days.map((entry) => entry.label)).toEqual(["6 Dec", "7 Dec", "8 Dec"]);
    expect(chart.days[1]?.total).toBeCloseTo(1.8289);
    expect(chart.max).toBe(2);
    expect(chart.totals).toEqual({
      chat_usd: "0.00290000",
      eval_answer_usd: "0.31740000",
      eval_judge_usd: "1.80170000",
    });
    expect(chart.total).toBe("2.12200000");
  });
});

describe("formatDay", () => {
  it("reads the API's day as a UTC date, whatever the browser's time zone", () => {
    expect(formatDay("2026-12-08")).toBe("8 Dec");
    expect(formatDay("2027-01-01")).toBe("1 Jan");
  });
});

describe("formatTick", () => {
  it.each([
    [0, "$0"],
    [0.5, "$0.5"],
    [0.0025, "$0.0025"],
    [2, "$2"],
  ])("labels %s as %s", (value, expected) => {
    expect(formatTick(value)).toBe(expected);
  });
});
