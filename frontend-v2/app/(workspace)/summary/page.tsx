import { SummaryActions } from "@/components/summary/summary-actions";
import { SummaryView } from "@/components/summary/summary-view";
import { PageHeader } from "@/components/ui/page-header";
import { RequirePaper } from "@/components/ui/states";

export const metadata = { title: "Summary" };

export default function SummaryPage() {
  return (
    <>
      <PageHeader
        title="Summary"
        description="The 11-field grounded summary. Each field links to the passages it was written from."
        actions={<SummaryActions />}
      />
      <RequirePaper>
        <SummaryView />
      </RequirePaper>
    </>
  );
}
