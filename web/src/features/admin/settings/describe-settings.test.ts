import { describe, expect, it } from "vitest";
import type { AdminSettings } from "@/lib/api/generated/model";
import { changesFrom, checkBudget, formatPrice, formFrom, hasChanges } from "./describe-settings";

const SETTINGS: AdminSettings = {
  model: "claude-haiku-5-5",
  daily_budget_usd: "1.00",
  enabled: true,
  max_daily_budget_usd: "20",
  models: [
    {
      id: "claude-haiku-5-5",
      label: "Claude Haiku 5.5",
      input_usd_per_mtok: "1.00",
      output_usd_per_mtok: "5.00",
    },
  ],
};

describe("checkBudget", () => {
  it.each(["0", "1", "2.5", "2.50", "20", "20.00", " 3.10 "])("accepts %j", (input) => {
    expect(checkBudget(input, "20")).toBeNull();
  });

  it("asks for an amount when the field is empty", () => {
    expect(checkBudget("  ", "20")).toMatch(/enter an amount/i);
  });

  it.each(["abc", "2,50", "$2", "-1", "1.005", "1e3"])(
    "rejects %j as not dollars and cents",
    (input) => {
      expect(checkBudget(input, "20")).toMatch(/dollars and cents/i);
    },
  );

  it("rejects more than the ceiling", () => {
    expect(checkBudget("20.01", "20")).toBe("The daily budget can be at most $20.");
  });
});

describe("changesFrom", () => {
  it("is empty when nothing changed", () => {
    const changes = changesFrom(SETTINGS, formFrom(SETTINGS));
    expect(changes).toEqual({});
    expect(hasChanges(changes)).toBe(false);
  });

  it("treats the same amount written differently as unchanged", () => {
    expect(changesFrom(SETTINGS, { model: SETTINGS.model, budget: "1" })).toEqual({});
    expect(changesFrom(SETTINGS, { model: SETTINGS.model, budget: " 1.0 " })).toEqual({});
  });

  it("sends only what changed, the budget trimmed", () => {
    expect(changesFrom(SETTINGS, { model: SETTINGS.model, budget: " 2.50 " })).toEqual({
      daily_budget_usd: "2.50",
    });
    expect(changesFrom(SETTINGS, { model: "claude-sonnet-5-5", budget: "1.00" })).toEqual({
      model: "claude-sonnet-5-5",
    });
  });
});

describe("formatPrice", () => {
  it("shows whole dollars plainly and fractions with cents", () => {
    const model = SETTINGS.models[0]!;
    expect(formatPrice(model)).toBe("$1 in, $5 out per million tokens");
    const cheap = { ...model, input_usd_per_mtok: "0.10", output_usd_per_mtok: "0.50" };
    expect(formatPrice(cheap)).toBe("$0.10 in, $0.50 out per million tokens");
    expect(formatPrice({ ...cheap, input_usd_per_mtok: "0.125" })).toBe(
      "$0.125 in, $0.50 out per million tokens",
    );
  });
});
