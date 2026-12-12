// The workspace pages, grouped as the sidebar shows them. One list for the shell, the
// landing page and anything else that links to a page. Each page lives in
// app/(workspace)/<path>/page.tsx.

import {
  Activity,
  FileText,
  Image as ImageIcon,
  MessageSquare,
  Network,
  Presentation,
  Sparkles,
  Table2,
  UploadCloud,
  type LucideIcon,
} from "lucide-react";

export interface NavItem {
  href: string;
  label: string;
  icon: LucideIcon;
}

export interface NavGroup {
  label: string;
  items: NavItem[];
}

export const NAV_GROUPS: NavGroup[] = [
  {
    label: "Paper",
    items: [
      { href: "/upload", label: "Upload", icon: UploadCloud },
      { href: "/summary", label: "Summary", icon: Sparkles },
      { href: "/manuscript", label: "Manuscript", icon: FileText },
      { href: "/figures", label: "Figures", icon: ImageIcon },
    ],
  },
  {
    label: "Explore",
    items: [
      { href: "/graph", label: "Knowledge graph", icon: Network },
      { href: "/results", label: "Results", icon: Table2 },
      { href: "/chat", label: "Chat", icon: MessageSquare },
    ],
  },
  {
    label: "Outputs",
    items: [
      { href: "/presentations", label: "Presentations", icon: Presentation },
    ],
  },
  {
    label: "System",
    items: [
      { href: "/status", label: "Status", icon: Activity },
    ],
  },
];

export const NAV_ITEMS: NavItem[] = NAV_GROUPS.flatMap((group) => group.items);

/** The figure anchor the manuscript's placeholders and the chat link to. */
export function figureHref(pictureIndex: number): string {
  return `/figures#picture-${pictureIndex}`;
}
