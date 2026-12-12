// Button classes shared by the upload page's components.

const base =
  "inline-flex items-center justify-center gap-2 rounded-md px-3.5 py-2 text-sm font-medium transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent disabled:cursor-not-allowed disabled:opacity-60";

export const primaryButton = `${base} bg-accent text-accent-foreground hover:bg-accent/90`;
export const secondaryButton = `${base} border border-border bg-surface-2 text-foreground hover:border-accent/50 hover:text-accent`;
export const dangerButton = `${base} border border-danger/40 text-danger hover:bg-danger/10`;
