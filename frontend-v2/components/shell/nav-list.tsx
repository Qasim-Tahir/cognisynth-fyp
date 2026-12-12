"use client";

// The sidebar's page links, grouped by NAV_GROUPS. The current page carries aria-current.

import Link from "next/link";
import { usePathname } from "next/navigation";

import { NAV_GROUPS } from "@/lib/nav";
import { cn } from "@/lib/utils";

export function NavList({ onNavigate }: { onNavigate?: () => void }) {
  const pathname = usePathname();
  return (
    <nav aria-label="Pages" className="space-y-5">
      {NAV_GROUPS.map((group) => (
        <div key={group.label}>
          <h2 className="mb-1 px-3 text-[13px] font-semibold text-subtle">{group.label}</h2>
          <ul className="space-y-0.5">
            {group.items.map(({ href, label, icon: Icon }) => {
              const active = pathname === href || pathname.startsWith(`${href}/`);
              return (
                <li key={href}>
                  <Link
                    href={href}
                    onClick={onNavigate}
                    aria-current={active ? "page" : undefined}
                    className={cn(
                      // The current page is a white tab of the sheet it opens.
                      "flex items-center gap-2.5 rounded-sm border px-3 py-1.5",
                      active
                        ? "border-border bg-surface font-semibold text-foreground"
                        : "border-transparent text-muted hover:text-foreground hover:underline hover:decoration-border hover:underline-offset-4",
                    )}
                  >
                    <Icon aria-hidden className={cn("h-4 w-4 shrink-0", active ? "text-accent" : "text-subtle")} />
                    {label}
                  </Link>
                </li>
              );
            })}
          </ul>
        </div>
      ))}
    </nav>
  );
}
