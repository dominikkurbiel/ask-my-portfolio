"use client";

import { useState } from "react";
import type { DailyCostEntry } from "@/lib/api/generated/model";
import { formatCost } from "../conversations/describe-conversations";
import { COST_SERIES, describeCostChart, formatTick } from "./describe-dashboard";

// About six date labels under the axis, counted back from today so today always has one
const X_LABELS = 6;

/**
 * Spending per day as stacked columns, one colour per origin. Built from plain HTML boxes, not
 * a chart library: heights are percentages of the axis, so it resizes with the panel for free.
 * The pointer or the arrow keys pick a day for the readout; the table view has every value.
 */
export function CostChart({ entries }: { entries: DailyCostEntry[] }) {
  const chart = describeCostChart(entries);
  const [active, setActive] = useState<number | null>(null);
  const labelEvery = Math.max(1, Math.ceil(chart.days.length / X_LABELS));
  const last = chart.days.length - 1;
  const selected = active === null ? undefined : chart.days[active];

  function onKeyDown(event: React.KeyboardEvent) {
    const moves: Partial<Record<string, number>> = {
      ArrowLeft: (active ?? last + 1) - 1,
      ArrowRight: (active ?? -1) + 1,
      Home: 0,
      End: last,
    };
    const next = moves[event.key];
    if (next === undefined) return;
    event.preventDefault();
    setActive(Math.min(Math.max(next, 0), last));
  }

  return (
    <div className="admin-chart">
      <ul className="admin-legend" aria-label="Series">
        {COST_SERIES.map((series) => (
          <li key={series.key}>
            <span className={`admin-legend__swatch admin-series--${series.key}`} aria-hidden />
            {series.label}
            <strong>{formatCost(chart.totals[series.key])}</strong>
          </li>
        ))}
      </ul>

      <div className="admin-chart__frame">
        <div className="admin-chart__ticks" aria-hidden>
          {chart.ticks.map((tick) => (
            <div
              key={tick}
              className="admin-chart__tick"
              style={{ bottom: `${(tick / chart.max) * 100}%` }}
            >
              <span>{formatTick(tick)}</span>
            </div>
          ))}
        </div>

        <div
          className="admin-chart__plot"
          role="group"
          aria-label="Spending per day. Use the arrow keys to read a day; the table below has every value."
          tabIndex={0}
          onKeyDown={onKeyDown}
          onBlur={() => setActive(null)}
          onPointerLeave={() => setActive(null)}
        >
          {chart.days.map((day, index) => (
            <div
              key={day.day}
              className={`admin-chart__day${index === active ? " admin-chart__day--active" : ""}`}
              onPointerEnter={() => setActive(index)}
            >
              <div className="admin-chart__stack">
                {COST_SERIES.filter((series) => day.values[series.key] > 0).map((series) => (
                  <div
                    key={series.key}
                    className={`admin-chart__segment admin-series--${series.key}`}
                    style={{ height: `${(day.values[series.key] / chart.max) * 100}%` }}
                  />
                ))}
              </div>
              {(last - index) % labelEvery === 0 && (
                <span className="admin-chart__label" aria-hidden>
                  {day.label}
                </span>
              )}
            </div>
          ))}

          {selected && active !== null && (
            <div
              className={`admin-tooltip${active > last / 2 ? " admin-tooltip--left" : ""}`}
              style={{ left: `${((active + 0.5) / chart.days.length) * 100}%` }}
              role="status"
            >
              <p className="admin-tooltip__day">{selected.label}</p>
              <dl>
                {COST_SERIES.map((series) => (
                  <div key={series.key}>
                    <dt>
                      <span
                        className={`admin-tooltip__key admin-series--${series.key}`}
                        aria-hidden
                      />
                      {series.label}
                    </dt>
                    <dd>{formatCost(String(selected.values[series.key]))}</dd>
                  </div>
                ))}
              </dl>
            </div>
          )}
        </div>
      </div>

      <details className="admin-chart__table">
        <summary>Show as a table</summary>
        <div className="admin-table-scroll">
          <table className="admin-table">
            <thead>
              <tr>
                <th scope="col">Day</th>
                {COST_SERIES.map((series) => (
                  <th key={series.key} scope="col" className="admin-table__number">
                    {series.label}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {/* Exact strings from the API, newest day first */}
              {[...entries].reverse().map((entry) => (
                <tr key={entry.day}>
                  <td className="admin-table__muted">{entry.day}</td>
                  {COST_SERIES.map((series) => (
                    <td key={series.key} className="admin-table__number">
                      {formatCost(entry[series.key])}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </div>
  );
}
