import { ManuscriptActions } from "@/components/manuscript/manuscript-actions";
import { ManuscriptView } from "@/components/manuscript/manuscript-view";
import { PageHeader } from "@/components/ui/page-header";
import { RequirePaper } from "@/components/ui/states";

export const metadata = { title: "Manuscript" };

export default function ManuscriptPage() {
  return (
    <>
      <PageHeader
        title="Manuscript"
        description="The paper as parsed: text, tables, formulas and figure descriptions."
        actions={<ManuscriptActions />}
      />
      <RequirePaper>
        <ManuscriptView />
      </RequirePaper>
    </>
  );
}
