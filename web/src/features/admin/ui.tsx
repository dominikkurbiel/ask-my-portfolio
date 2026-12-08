import Link from "next/link";

/**
 * The admin panel's building blocks. Pages compose these instead of styling their own markup, so
 * every page has the same header, panels and states.
 */

export function PageHeader({
  title,
  description,
  back,
  actions,
}: {
  title: string;
  description?: React.ReactNode;
  back?: { href: string; label: string };
  actions?: React.ReactNode;
}) {
  return (
    <header className="admin-page-header">
      <div>
        {back && (
          <p className="admin-page-header__back">
            <Link href={back.href}>{back.label}</Link>
          </p>
        )}
        <h1>{title}</h1>
        {description && <p className="admin-page-header__description">{description}</p>}
      </div>
      {actions}
    </header>
  );
}

export function Panel({
  title,
  actions,
  footer,
  children,
  as: Element = "section",
}: {
  title?: string;
  actions?: React.ReactNode;
  footer?: React.ReactNode;
  children: React.ReactNode;
  as?: "section" | "article" | "li";
}) {
  return (
    <Element className="admin-panel">
      {title && (
        <div className="admin-panel__header">
          <h2>{title}</h2>
          {actions}
        </div>
      )}
      {children}
      {footer && <div className="admin-panel__footer">{footer}</div>}
    </Element>
  );
}

export type Tone = "ok" | "warning" | "error" | "muted";

export function Pill({ tone, children }: { tone: Tone; children: React.ReactNode }) {
  return <span className={`admin-pill admin-pill--${tone}`}>{children}</span>;
}

/** Loading, empty or error: what is going on, and a hint what to do about it. */
export function StateMessage({
  kind,
  title,
  hint,
}: {
  kind: "loading" | "empty" | "error";
  title: string;
  hint?: React.ReactNode;
}) {
  return (
    <div
      className={`admin-state admin-state--${kind}`}
      role={kind === "error" ? "alert" : kind === "loading" ? "status" : undefined}
    >
      <p className="admin-state__title">{title}</p>
      {hint && <p className="admin-state__hint">{hint}</p>}
    </div>
  );
}
