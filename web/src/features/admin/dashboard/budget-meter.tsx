import type { BudgetStatus } from "@/lib/api/generated/model";
import { Pill } from "../ui";
import { describeBudget } from "./describe-dashboard";

/** Today's chat spending against the daily budget: the one number that protects the wallet. */
export function BudgetMeter({ budget }: { budget: BudgetStatus }) {
  const view = describeBudget(budget);

  return (
    <section className="admin-panel admin-budget" aria-labelledby="budget-title">
      <div className="admin-budget__main">
        <h2 id="budget-title" className="admin-budget__title">
          Chat spending today
        </h2>
        <p className="admin-budget__figure">
          <span className="admin-budget__spent">{view.spent}</span>
          <span className="admin-budget__of">of {view.budget}</span>
        </p>
        <div
          className={`admin-meter admin-meter--${view.tone}`}
          role="meter"
          aria-label="Share of today's budget used"
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={Math.round(view.fill * 100)}
          aria-valuetext={view.percent ?? "No budget"}
        >
          <div className="admin-meter__fill" style={{ width: `${view.fill * 100}%` }} />
        </div>
        <p className="admin-budget__caption">
          {view.percent !== null && <strong>{view.percent} used</strong>}
          <span>Resets at midnight UTC. Eval runs don&apos;t count.</span>
        </p>
        {view.note && (
          <p className={`admin-budget__note admin-budget__note--${view.tone}`} role="status">
            {view.note}
          </p>
        )}
      </div>
      <dl className="admin-budget__facts">
        <div>
          <dt>Assistant</dt>
          <dd>
            {budget.enabled ? <Pill tone="ok">On</Pill> : <Pill tone="error">Switched off</Pill>}
          </dd>
        </div>
        <div>
          <dt>Model</dt>
          <dd className="admin-budget__model">{budget.model}</dd>
        </div>
      </dl>
    </section>
  );
}
