import { PageHeader, Panel, StateMessage } from "@/features/admin/ui";

export default function AdminDashboardPage() {
  return (
    <>
      <PageHeader title="Dashboard" description="Spending, traffic and feedback at a glance." />
      <Panel>
        <StateMessage
          kind="empty"
          title="The dashboard is on its way"
          hint="Budget, costs and feedback will show here. For now, open Conversations."
        />
      </Panel>
    </>
  );
}
