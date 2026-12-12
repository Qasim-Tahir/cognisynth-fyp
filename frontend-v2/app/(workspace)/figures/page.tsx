import { FiguresView } from "@/components/figures/figures-view";
import { PageHeader } from "@/components/ui/page-header";
import { RequirePaper } from "@/components/ui/states";

export const metadata = { title: "Figures" };

export default function FiguresPage() {
  return (
    <>
      <PageHeader
        title="Figures"
        description="Diagrams, charts and tables the parser cut out of the paper, each with the vision model's description."
      />
      <RequirePaper>
        <FiguresView />
      </RequirePaper>
    </>
  );
}
