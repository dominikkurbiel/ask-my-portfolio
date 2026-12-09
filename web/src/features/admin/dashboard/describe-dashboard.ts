/**
 * How the dashboard shows its numbers: the budget gauge, the cost chart's scale and series, and
 * day labels, decided in pure functions; the components only render the results.
 */
import type { BudgetStatus, DailyCostEntry } from "@/lib/api/generated/model";
import { formatCost, totalCost } from "../conversations/describe-conversations";

/** The windows the dashboard offers, in days. */
export const DASHBOARD_RANGES = [7, 30, 90] as const;
export type DashboardRange = (typeof DASHBOARD_RANGES)[number];
export const DEFAULT_RANGE: DashboardRange = 30;

export type BudgetView = {
  spent: string;
  budget: string;
  /** "85%"; null when the budget is $0 and a share means nothing */
  percent: string | null;
  /** How much of the meter to fill, 0 to 1 (over budget stays full) */
  fill: number;
  tone: "accent" | "warning" | "error";
  /** What the admin should know, when there is something to know */
  note: string | null;
};

export function describeBudget(budget: BudgetStatus): BudgetView {
  const share = budget.share === null ? null : Number(budget.share);
  const tone =
    budget.level === "exceeded" ? "error" : budget.level === "warning" ? "warning" : "accent";
  return {
    spent: formatCost(budget.spent_today_usd),
    budget: formatCost(budget.daily_budget_usd),
    percent: share === null ? null : formatPercent(share),
    fill: share === null ? 1 : Math.min(Math.max(share, 0), 1),
    tone,
    note: budgetNote(budget, share),
  };
}

function budgetNote(budget: BudgetStatus, share: number | null): string | null {
  if (!budget.enabled) return "The assistant is switched off: visitors can't ask anything.";
  if (share === null) return "The daily budget is $0: the assistant answers nothing.";
  if (budget.level === "exceeded") {
    return "Today's budget is used up: new questions are refused until midnight UTC.";
  }
  if (budget.level === "warning") return "Most of today's budget is used.";
  return null;
}

/** Whole percent; never rounds up to 100% before the budget is actually used up. */
export function formatPercent(share: number): string {
  if (share > 0 && share < 0.01) return "<1%";
  const percent = share < 1 ? Math.floor(share * 100) : Math.round(share * 100);
  return `${percent}%`;
}

/** The chart's series, bottom of the stack first. Colours live in CSS, by key. */
export const COST_SERIES = [
  { key: "chat_usd", label: "Chat" },
  { key: "eval_answer_usd", label: "Eval answers" },
  { key: "eval_judge_usd", label: "Eval judge" },
] as const satisfies readonly { key: keyof DailyCostEntry; label: string }[];

export type CostSeriesKey = (typeof COST_SERIES)[number]["key"];

export type CostChart = {
  days: { day: string; label: string; values: Record<CostSeriesKey, number>; total: number }[];
  /** The top of the y axis: a round number at or above the highest day */
  max: number;
  ticks: number[];
  /** Exact totals over the window, per series and overall, for the legend and the table */
  totals: Record<CostSeriesKey, string>;
  total: string;
};

/**
 * The chart's geometry in plain numbers (pixels don't need exact decimals); the totals stay
 * exact decimal strings, since they are shown as money.
 */
export function describeCostChart(entries: DailyCostEntry[]): CostChart {
  const days = entries.map((entry) => {
    const values = {
      chat_usd: Number(entry.chat_usd),
      eval_answer_usd: Number(entry.eval_answer_usd),
      eval_judge_usd: Number(entry.eval_judge_usd),
    };
    const total = values.chat_usd + values.eval_answer_usd + values.eval_judge_usd;
    return { day: entry.day, label: formatDay(entry.day), values, total };
  });
  const scale = niceScale(Math.max(0, ...days.map((day) => day.total)));
  const totals = {
    chat_usd: totalCost(entries.map((entry) => entry.chat_usd)),
    eval_answer_usd: totalCost(entries.map((entry) => entry.eval_answer_usd)),
    eval_judge_usd: totalCost(entries.map((entry) => entry.eval_judge_usd)),
  };
  return {
    days,
    ...scale,
    totals,
    total: totalCost(Object.values(totals)),
  };
}

const STEPS = [1, 2, 2.5, 5, 10];
const INTERVALS = 4;

/**
 * A y axis from 0 to a round number at or above `highest`, in four equal steps of 1, 2, 2.5 or
 * 5 times a power of ten. An empty chart still gets a small axis instead of a division by zero.
 */
export function niceScale(highest: number): { max: number; ticks: number[] } {
  const target = highest > 0 ? highest / INTERVALS : 0.0025;
  const magnitude = 10 ** Math.floor(Math.log10(target));
  const step = (STEPS.find((candidate) => candidate * magnitude >= target) ?? 10) * magnitude;
  // Rounded to the step's precision: 0.1 * 3 is 0.30000000000000004 in floating point
  const digits = Math.max(0, -Math.floor(Math.log10(step)) + 2);
  const ticks = Array.from({ length: INTERVALS + 1 }, (_, index) =>
    Number((step * index).toFixed(digits)),
  );
  return { max: ticks[INTERVALS] ?? step * INTERVALS, ticks };
}

const DAY = new Intl.DateTimeFormat("en-GB", { day: "numeric", month: "short", timeZone: "UTC" });

/** "8 Dec" for "2026-12-08": the API's days are UTC calendar days. */
export function formatDay(isoDay: string): string {
  const date = new Date(`${isoDay}T00:00:00Z`);
  return Number.isNaN(date.getTime()) ? isoDay : DAY.format(date);
}

/** Axis labels: money without trailing zeros, "$0" at the baseline. */
export function formatTick(value: number): string {
  if (value === 0) return "$0";
  return `$${Number(value.toPrecision(3))}`;
}
