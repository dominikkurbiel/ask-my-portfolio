/**
 * The settings form's decisions: what changed, whether the budget can be sent, how a model's
 * price reads. The API checks everything again; these only spare the admin a round trip.
 */
import type { AdminSettings, ModelOption, SettingsUpdate } from "@/lib/api/generated/model";
import { totalCost } from "../conversations/describe-conversations";

export type SettingsForm = { model: string; budget: string };

export function formFrom(settings: AdminSettings): SettingsForm {
  return { model: settings.model, budget: settings.daily_budget_usd };
}

// Dollars and at most cents: what a person types for a daily budget
const AMOUNT = /^\d+(\.\d{1,2})?$/;

/** Why the typed budget can't be saved, or null when it can. */
export function checkBudget(input: string, max: string): string | null {
  const amount = input.trim();
  if (amount === "") return "Enter an amount, for example 1.00.";
  if (!AMOUNT.test(amount)) return "Use dollars and cents, for example 2.50.";
  // Safe as floats: both have at most cents, far from where doubles lose precision
  if (Number(amount) > Number(max)) {
    return `The daily budget can be at most $${max}.`;
  }
  return null;
}

/** Only the fields that differ from what is stored: the PATCH body. */
export function changesFrom(settings: AdminSettings, form: SettingsForm): SettingsUpdate {
  const changes: SettingsUpdate = {};
  if (form.model !== settings.model) changes.model = form.model;
  const budget = form.budget.trim();
  if (!sameAmount(budget, settings.daily_budget_usd)) changes.daily_budget_usd = budget;
  return changes;
}

export function hasChanges(changes: SettingsUpdate): boolean {
  return Object.keys(changes).length > 0;
}

/** "2.5" and "2.50" are the same budget; compared exactly, not as floats. */
function sameAmount(a: string, b: string): boolean {
  if (!AMOUNT.test(a) || !/^\d+(\.\d+)?$/.test(b)) return a === b;
  return totalCost([a]) === totalCost([b]);
}

/** "$1 in, $5 out per million tokens" */
export function formatPrice(model: ModelOption): string {
  return `${dollars(model.input_usd_per_mtok)} in, ${dollars(model.output_usd_per_mtok)} out per million tokens`;
}

/** Whole dollars without decimals ("$2"), anything else with at least cents ("$0.10"). */
function dollars(amount: string): string {
  const value = Number(amount);
  if (Number.isInteger(value)) return `$${value}`;
  const decimals = Math.max(2, (value.toString().split(".")[1] ?? "").length);
  return `$${value.toFixed(decimals)}`;
}
