"use client";

import { useQueryClient } from "@tanstack/react-query";
import { useId, useState } from "react";
import {
  getGetDashboardQueryKey,
  getGetSettingsQueryKey,
  useGetSettings,
  useUpdateSettings,
} from "@/lib/api/generated/admin/admin";
import type { AdminSettings, SettingsUpdate } from "@/lib/api/generated/model";
import { PageHeader, Panel, Pill, StateMessage } from "../ui";
import { changesFrom, checkBudget, formatPrice, formFrom, hasChanges } from "./describe-settings";

/** The runtime settings: the kill switch, and the model and budget the chat runs on. */
export function SettingsView() {
  const settings = useGetSettings();
  const response = settings.data;
  const [saved, setSaved] = useState<string | null>(null);

  const header = (
    <PageHeader
      title="Settings"
      description="What the public chat runs on. Changes apply to the next question."
      actions={
        <p className="admin-saved" role="status">
          {saved}
        </p>
      }
    />
  );

  if (settings.isPending) {
    return (
      <>
        {header}
        <Panel>
          <StateMessage kind="loading" title="Loading the settings…" />
        </Panel>
      </>
    );
  }
  if (settings.isError || response === undefined || response.status !== 200) {
    return (
      <>
        {header}
        <Panel>
          <StateMessage
            kind="error"
            title="Couldn't load the settings"
            hint="Check that the API is running, then reload the page."
          />
        </Panel>
      </>
    );
  }

  return (
    <>
      {header}
      <div className="admin-stack">
        <KillSwitch settings={response.data} onSaved={setSaved} />
        {/* Keyed by the stored values: after a save the form starts again from them */}
        <ModelAndBudget
          key={`${response.data.model}:${response.data.daily_budget_usd}`}
          settings={response.data}
          onSaved={setSaved}
        />
      </div>
    </>
  );
}

/** Saves a change; on success the page shows the stored settings, and the dashboard refetches. */
function useSaveSettings(
  onSaved: (message: string) => void,
  message: (changes: SettingsUpdate) => string,
) {
  const queryClient = useQueryClient();
  return useUpdateSettings({
    mutation: {
      onMutate: () => onSaved(""),
      onSuccess: (response, { data }) => {
        if (response.status !== 200) return;
        onSaved(message(data));
        queryClient.setQueryData(getGetSettingsQueryKey(), response);
        void queryClient.invalidateQueries({ queryKey: getGetDashboardQueryKey() });
      },
    },
  });
}

type SectionProps = { settings: AdminSettings; onSaved: (message: string) => void };

function KillSwitch({ settings, onSaved }: SectionProps) {
  const save = useSaveSettings(onSaved, ({ enabled }) =>
    enabled ? "Assistant switched on." : "Assistant switched off.",
  );
  const [confirming, setConfirming] = useState(false);
  const failed = save.isError || (save.data !== undefined && save.data.status !== 200);

  function setEnabled(enabled: boolean) {
    setConfirming(false);
    save.mutate({ data: { enabled } });
  }

  return (
    <Panel
      title="Assistant"
      actions={
        settings.enabled ? <Pill tone="ok">On</Pill> : <Pill tone="error">Switched off</Pill>
      }
    >
      <div className="admin-panel__body admin-switch">
        <p className="admin-switch__text">
          {settings.enabled
            ? "Visitors can ask questions. Switching off stops every call to the model at once, whatever the budget."
            : "Visitors see that the assistant is unavailable, and nothing is spent. Switch it on to answer again."}
        </p>
        <div className="admin-switch__actions">
          {settings.enabled && !confirming && (
            <button type="button" className="admin-button" onClick={() => setConfirming(true)}>
              Switch off
            </button>
          )}
          {settings.enabled && confirming && (
            <>
              <button
                type="button"
                className="admin-button admin-button--danger"
                onClick={() => setEnabled(false)}
                disabled={save.isPending}
              >
                {save.isPending ? "Switching off…" : "Yes, switch off"}
              </button>
              <button type="button" className="admin-button" onClick={() => setConfirming(false)}>
                Cancel
              </button>
            </>
          )}
          {!settings.enabled && (
            <button
              type="button"
              className="admin-button admin-button--primary"
              onClick={() => setEnabled(true)}
              disabled={save.isPending}
            >
              {save.isPending ? "Switching on…" : "Switch on"}
            </button>
          )}
        </div>
        {failed && (
          <p className="admin-field__error" role="alert">
            Couldn&apos;t change the switch. Try again.
          </p>
        )}
      </div>
    </Panel>
  );
}

function ModelAndBudget({ settings, onSaved }: SectionProps) {
  const save = useSaveSettings(onSaved, () => "Changes saved.");
  const [form, setForm] = useState(() => formFrom(settings));
  const [touched, setTouched] = useState(false);
  const budgetId = useId();

  const budgetProblem = checkBudget(form.budget, settings.max_daily_budget_usd);
  const changes = changesFrom(settings, form);
  const result = save.data;
  // The API's own reasons, per setting (it checks everything again)
  const rejected = result?.status === 400 ? result.data.errors : {};
  const budgetError = (touched ? budgetProblem : null) ?? rejected.daily_budget_usd;
  const otherFailure =
    save.isError || (result !== undefined && result.status !== 200 && result.status !== 400);

  function submit(event: React.FormEvent) {
    event.preventDefault();
    setTouched(true);
    if (budgetProblem !== null || !hasChanges(changes)) return;
    save.mutate({ data: changes satisfies SettingsUpdate });
  }

  return (
    <Panel title="Model and budget">
      <form className="admin-panel__body admin-form" onSubmit={submit} noValidate>
        <fieldset className="admin-field">
          <legend className="admin-field__label">Model that answers visitors</legend>
          <div className="admin-choices">
            {settings.models.map((model) => (
              <label key={model.id} className="admin-choice">
                <input
                  type="radio"
                  name="model"
                  value={model.id}
                  checked={form.model === model.id}
                  onChange={() => setForm({ ...form, model: model.id })}
                />
                <span className="admin-choice__text">
                  <span className="admin-choice__label">
                    {model.label}
                    {model.id === settings.model && <Pill tone="muted">Current</Pill>}
                  </span>
                  <span className="admin-choice__hint">{formatPrice(model)}</span>
                </span>
              </label>
            ))}
          </div>
          {rejected.model && (
            <p className="admin-field__error" role="alert">
              {rejected.model}
            </p>
          )}
        </fieldset>

        <div className="admin-field">
          <label className="admin-field__label" htmlFor={budgetId}>
            Daily budget
          </label>
          <p className="admin-field__hint" id={`${budgetId}-hint`}>
            The most the chat may spend per day (UTC), up to ${settings.max_daily_budget_usd}. 0
            pauses spending. Eval runs have their own limit.
          </p>
          <div className={`admin-money${budgetError ? " admin-money--invalid" : ""}`}>
            <span aria-hidden>$</span>
            <input
              id={budgetId}
              inputMode="decimal"
              autoComplete="off"
              value={form.budget}
              onChange={(event) => setForm({ ...form, budget: event.target.value })}
              onBlur={() => setTouched(true)}
              aria-invalid={budgetError ? true : undefined}
              aria-describedby={`${budgetId}-hint${budgetError ? ` ${budgetId}-error` : ""}`}
            />
          </div>
          {budgetError && (
            <p className="admin-field__error" id={`${budgetId}-error`} role="alert">
              {budgetError}
            </p>
          )}
        </div>

        <div className="admin-form__actions">
          <button
            type="submit"
            className="admin-button admin-button--primary"
            disabled={save.isPending || !hasChanges(changes)}
          >
            {save.isPending ? "Saving…" : "Save changes"}
          </button>
          {otherFailure && (
            <p className="admin-field__error" role="alert">
              Couldn&apos;t save the changes. Try again.
            </p>
          )}
        </div>
      </form>
    </Panel>
  );
}
