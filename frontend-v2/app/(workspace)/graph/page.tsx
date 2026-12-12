import { GraphWorkspace } from "@/components/graph/graph-workspace";
import { PageHeader } from "@/components/ui/page-header";
import { RequirePaper } from "@/components/ui/states";

export const metadata = { title: "Knowledge graph" };

export default function GraphPage() {
  return (
    <>
      <PageHeader
        title="Knowledge graph"
        description="The entities and relations extracted from this paper. Click an entity to see where each relation came from."
      />
      <RequirePaper>
        <GraphWorkspace />
      </RequirePaper>
    </>
  );
}
