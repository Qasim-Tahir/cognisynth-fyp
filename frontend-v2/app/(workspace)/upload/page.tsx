// The upload page works with no paper, so it sits outside RequirePaper. The title is the
// page's only <h1>; everything else is in the client workspace.

import { UploadWorkspace } from "@/components/upload/upload-workspace";
import { PageHeader } from "@/components/ui/page-header";

export const metadata = { title: "Upload · CogniSynth" };

export default function UploadPage() {
  return (
    <>
      <PageHeader
        title="Upload a paper"
        description="Turn a research paper PDF into a knowledge graph and a grounded summary."
      />
      <UploadWorkspace />
    </>
  );
}
