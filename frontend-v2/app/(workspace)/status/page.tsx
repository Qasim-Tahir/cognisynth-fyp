"use client";

// Status: what the server and the selected paper are doing right now. Everything here is
// read live (GET only) and re-read with Refresh. It renders with or without a paper, so
// it does not use RequirePaper.

import { Loader2, RefreshCw } from "lucide-react";

import {
  AboutCard,
  ChatCard,
  isUnreachable,
  PaperStatusCard,
  PipelineCard,
  ServerCard,
} from "@/components/status/status-sections";
import { useServerStatus } from "@/components/status/use-server-status";
import { ErrorState, LoadingState } from "@/components/ui/states";
import { PageHeader } from "@/components/ui/page-header";
import { usePaper } from "@/context/paper-context";
import { API_BASE_URL } from "@/lib/api";

export default function StatusPage() {
  const { loading, health, pipeline, chat, checkedAt, refresh } = useServerStatus();
  const { status, paper, error, identity, library, unavailable } = usePaper();

  const firstLoad = loading && !checkedAt;
  const unreachable = isUnreachable(health.error);

  return (
    <>
      <PageHeader
        title="Status"
        description={checkedAt ? `Checked at ${checkedAt.toLocaleTimeString()}.` : "Live state of the server and the selected paper."}
        actions={
          <button
            type="button"
            onClick={() => void refresh()}
            disabled={loading}
            className="inline-flex items-center gap-2 rounded-md border border-border px-3 py-1.5 text-sm font-medium text-foreground hover:bg-surface-2 disabled:opacity-60"
          >
            {loading ? <Loader2 aria-hidden className="h-4 w-4 animate-spin" /> : <RefreshCw aria-hidden className="h-4 w-4" />}
            Refresh
          </button>
        }
      />

      <div className="space-y-4">
        {firstLoad ? (
          <LoadingState label="Checking the server…" />
        ) : unreachable ? (
          <ErrorState error={health.error} title={`Server unreachable at ${API_BASE_URL}`} onRetry={() => void refresh()} />
        ) : (
          <div className="grid gap-4 md:grid-cols-2">
            <ServerCard health={health} />
            <PipelineCard pipeline={pipeline} />
            <ChatCard chat={chat} selected={identity} />
          </div>
        )}

        <PaperStatusCard
          status={status}
          paper={paper}
          error={error}
          libraryCount={library.length}
          unavailableCount={unavailable.length}
        />
        <AboutCard />
      </div>
    </>
  );
}
