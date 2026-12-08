/**
 * How the admin panel shows conversations: costs, times, statuses and the trace, decided in
 * pure functions; the components only render the results.
 */
import type { CitedSource, RetrievedChunk } from "@/lib/api/generated/model";

/**
 * Dollars as the API sends them (an exact decimal string). Most answers cost a fraction of a
 * cent, so small amounts keep 4 decimals; anything from a cent up shows cents.
 */
export function formatCost(usd: string): string {
  const value = Number(usd);
  if (!Number.isFinite(value) || value <= 0) return "$0";
  if (value < 0.0001) return "<$0.0001";
  return `$${value.toFixed(value < 0.01 ? 4 : 2)}`;
}

export function formatDuration(ms: number | null): string {
  if (ms === null) return "-";
  if (ms < 1000) return `${Math.round(ms)} ms`;
  return `${(ms / 1000).toFixed(1)} s`;
}

const DATE_TIME = new Intl.DateTimeFormat("en-GB", {
  day: "numeric",
  month: "short",
  hour: "2-digit",
  minute: "2-digit",
});

/** "7 Dec, 14:05" in the admin's own time zone. */
export function formatDateTime(iso: string): string {
  const date = new Date(iso);
  return Number.isNaN(date.getTime()) ? iso : DATE_TIME.format(date);
}

export type StatusTone = "ok" | "warning" | "error" | "muted";

const STATUSES: Partial<Record<string, { label: string; tone: StatusTone }>> = {
  ok: { label: "answered", tone: "ok" },
  truncated: { label: "cut at max tokens", tone: "warning" },
  refused: { label: "refused by the model", tone: "warning" },
  rejected: { label: "stopped by a guardrail", tone: "warning" },
  cancelled: { label: "visitor left", tone: "muted" },
  error: { label: "error", tone: "error" },
};

export function describeStatus(status: string): { label: string; tone: StatusTone } {
  return STATUSES[status] ?? { label: status, tone: "muted" };
}

export type TracedChunk = RetrievedChunk & { cited: boolean };

/** The retrieved chunks, each marked if the model cited it in the answer. */
export function markCited(retrieved: RetrievedChunk[], sources: CitedSource[]): TracedChunk[] {
  const cited = new Set(sources.map((source) => source.chunk_id));
  return retrieved.map((chunk) => ({ ...chunk, cited: cited.has(chunk.chunk_id) }));
}

/** "cv.md › Experience › Acme": where a chunk comes from. */
export function chunkLocation(chunk: { document_path: string; heading_path: string[] }): string {
  return [chunk.document_path, ...chunk.heading_path].join(" › ");
}

/**
 * The exact sum of decimal dollar strings. Added as whole units of 1e-8 dollars (the database
 * keeps 8 decimals): 0.1 + 0.2 in floating point is 0.30000000000000004.
 */
export function totalCost(costs: string[]): string {
  const total = costs.reduce((sum, cost) => sum + toUnits(cost), 0n);
  const whole = total / UNITS_PER_DOLLAR;
  const fraction = (total % UNITS_PER_DOLLAR).toString().padStart(8, "0");
  return `${whole}.${fraction}`;
}

const UNITS_PER_DOLLAR = 100_000_000n;

function toUnits(cost: string): bigint {
  const match = /^(\d+)(?:\.(\d{0,8}))?$/.exec(cost.trim());
  if (!match) return 0n;
  const [, whole = "0", fraction = ""] = match;
  return BigInt(whole) * UNITS_PER_DOLLAR + BigInt(fraction.padEnd(8, "0"));
}
