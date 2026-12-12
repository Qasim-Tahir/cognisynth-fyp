import { ResultsView } from "@/components/results/results-view";
import { PageHeader } from "@/components/ui/page-header";
import { RequirePaper } from "@/components/ui/states";

export const metadata = { title: "Results" };

export default function ResultsPage() {
  return (
    <>
      <PageHeader
        title="Reported results"
        description="Scores the knowledge graph copied from the paper's tables, each linked to the table it came from."
      />
      <RequirePaper>
        <ResultsView />
      </RequirePaper>
    </>
  );
}
