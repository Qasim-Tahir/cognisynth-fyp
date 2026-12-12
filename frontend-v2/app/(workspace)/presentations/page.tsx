import { PresentationsView } from "@/components/presentations/presentations-view";
import { PageHeader } from "@/components/ui/page-header";
import { RequirePaper } from "@/components/ui/states";

export const metadata = { title: "Presentations" };

export default function PresentationsPage() {
  return (
    <>
      <PageHeader
        title="Presentations"
        description="Load or build an editable slide deck from the selected paper's saved evidence."
      />
      <RequirePaper>
        <PresentationsView />
      </RequirePaper>
    </>
  );
}
