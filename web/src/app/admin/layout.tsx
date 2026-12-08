import type { Metadata } from "next";
import { Suspense } from "react";
import { AdminGate } from "@/features/admin/admin-gate";
import "./admin.css";

export const metadata: Metadata = {
  title: "Admin · Ask my portfolio",
  // Not a page for search engines
  robots: { index: false, follow: false },
};

export default function AdminLayout({ children }: { children: React.ReactNode }) {
  // Suspense: the gate reads the URL's query (sign_in_error), known only in the browser
  return (
    <div className="admin-root">
      <Suspense>
        <AdminGate>{children}</AdminGate>
      </Suspense>
    </div>
  );
}
