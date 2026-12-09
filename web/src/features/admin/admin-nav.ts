export type AdminSection = { href: string; label: string };

/** The sidebar's sections, in order. The dashboard comes first: it is where the panel opens. */
export const ADMIN_SECTIONS: readonly AdminSection[] = [
  { href: "/admin", label: "Dashboard" },
  { href: "/admin/conversations", label: "Conversations" },
  { href: "/admin/settings", label: "Settings" },
];

/**
 * The section the page at `pathname` belongs to: the longest href that is the path itself or a
 * parent of it, so /admin/conversations/abc marks Conversations, not Dashboard.
 */
export function activeSection(
  pathname: string,
  sections: readonly AdminSection[] = ADMIN_SECTIONS,
): AdminSection | undefined {
  return sections
    .filter(({ href }) => pathname === href || pathname.startsWith(`${href}/`))
    .reduce<AdminSection | undefined>(
      (best, section) => (best && best.href.length >= section.href.length ? best : section),
      undefined,
    );
}
