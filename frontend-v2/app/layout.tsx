import type { Metadata } from 'next'
import { Atkinson_Hyperlegible_Mono, Atkinson_Hyperlegible_Next, STIX_Two_Text } from 'next/font/google'
import { PaperProvider } from '@/context/paper-context'
import { THEME_BOOT_SCRIPT } from '@/lib/theme'
import './globals.css'

// STIX Two Text sets what you read (titles, summaries, the manuscript, answers): it is the
// scientific publishers' typeface and sits well next to KaTeX math. Atkinson Hyperlegible
// Next sets the interface; its Mono cut is used only for literal ids.
const text = STIX_Two_Text({ subsets: ['latin'], style: ['normal', 'italic'], variable: '--font-text' })
// next/font has no fallback metrics for the Atkinson cuts, so their fallbacks are named here.
const ui = Atkinson_Hyperlegible_Next({
  subsets: ['latin'],
  variable: '--font-ui',
  adjustFontFallback: false,
  fallback: ['ui-sans-serif', 'system-ui', 'sans-serif'],
})
const ids = Atkinson_Hyperlegible_Mono({
  subsets: ['latin'],
  variable: '--font-ids',
  adjustFontFallback: false,
  fallback: ['ui-monospace', 'monospace'],
})

export const metadata: Metadata = {
  title: 'CogniSynth',
  description: 'Read what a research paper claims, next to the passage that says it.',
}

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    // suppressHydrationWarning: the boot script may set data-theme on <html> before React hydrates.
    <html lang="en" className={`${text.variable} ${ui.variable} ${ids.variable}`} suppressHydrationWarning>
      <head>
        <script dangerouslySetInnerHTML={{ __html: THEME_BOOT_SCRIPT }} />
      </head>
      <body className="bg-background font-sans text-[15px] text-foreground antialiased">
        <PaperProvider>{children}</PaperProvider>
      </body>
    </html>
  )
}
