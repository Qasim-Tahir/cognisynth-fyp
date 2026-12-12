// The workspace frame (sidebar, paper switcher, mobile drawer). Pages only rely on it
// rendering `children` inside a scrollable <main id="main">.

import { AppShell } from "@/components/shell/app-shell";

export default function WorkspaceLayout({ children }: { children: React.ReactNode }) {
  return <AppShell>{children}</AppShell>;
}
