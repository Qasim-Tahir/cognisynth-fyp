// The landing page. It opens with what the product is for: a claim from a summary next to
// the passage it came from (a real pair from the saved "Attention Is All You Need" run:
// the Results field and chunk_00037). Then the four stages a paper goes through, which are
// a real sequence (server.js runs them in this order), and what each one gives you.

import Link from "next/link";

import { LandingActions } from "@/components/landing/landing-actions";
import { ThemeSwitch } from "@/components/ui/theme-switch";

const STAGES = [
  {
    name: "Parse",
    tool: "Docling, with a vision model for figures and formulas",
    gives: "The manuscript, its tables and its figures.",
  },
  {
    name: "Build the graph",
    tool: "Gemini or Groq extract entities and relations into Neo4j",
    gives: "The knowledge graph and the tables of reported results.",
  },
  {
    name: "Summarise",
    tool: "bge-m3 retrieval and bge-reranker, then checked answers",
    gives: "An 11-field summary that lists the passages behind each field, and slides.",
  },
  {
    name: "Answer questions",
    tool: "Graph and vector retrieval with verified citations",
    gives: "A chat whose answers cite the passages they used.",
  },
];

function Specimen() {
  return (
    <figure className="border-y border-border py-6 lg:border-y-0 lg:border-l lg:py-2 lg:pl-10" aria-label="Example: a summary sentence and the passage it came from">
      <figcaption className="text-[13px] text-subtle">
        From the summary of <cite className="font-serif not-italic text-muted">Attention Is All You Need</cite>, Results field
      </figcaption>

      <blockquote className="mt-3 font-serif text-xl leading-[1.55] text-foreground sm:text-[1.375rem]">
        The Transformer big model reaches state‑of‑the‑art BLEU scores of{" "}
        <mark className="highlight highlight-draw bg-transparent px-0.5">28.4 on WMT 2014 English‑German</mark>…
      </blockquote>

      <div className="mt-6 border-l-2 border-mark-edge pl-4">
        <p className="text-[13px] font-semibold text-foreground">The passage it cites: page 8, section 6.1 Machine Translation</p>
        <blockquote className="mt-2 font-serif text-[17px] leading-relaxed text-muted">
          …establishing a new state-of-the-art BLEU score of{" "}
          <mark className="highlight highlight-draw highlight-draw-late bg-transparent px-0.5">28.4</mark>.
        </blockquote>
      </div>
    </figure>
  );
}

export default function Home() {
  return (
    <div className="min-h-dvh bg-surface">
      <div className="mx-auto flex min-h-dvh w-full max-w-6xl flex-col px-4 sm:px-8">
        <header className="flex items-center justify-between border-b border-border py-5">
          <span className="font-serif text-xl font-semibold">CogniSynth</span>
          <div className="flex items-center gap-4">
            <Link href="/status" className="rounded-sm text-sm text-muted hover:text-foreground hover:underline hover:underline-offset-4">
              Server status
            </Link>
            <ThemeSwitch />
          </div>
        </header>

        <main className="flex-1">
          <section className="grid items-center gap-10 py-14 sm:py-20 lg:grid-cols-[minmax(0,7fr)_minmax(0,5fr)] lg:gap-14">
            <div>
              <h1 className="max-w-[18ch] text-balance font-serif text-[2.75rem] font-normal leading-[1.05] text-foreground sm:text-[3.5rem]">
                Read what a paper claims, next to the passage that says it.
              </h1>
              <p className="mt-6 max-w-[54ch] text-lg leading-relaxed text-muted">
                Upload a machine learning paper as a PDF. CogniSynth builds a knowledge graph from it, writes a summary that lists its
                sources, and answers your questions with the passages it used.
              </p>
              <div className="mt-8">
                <LandingActions />
              </div>
            </div>
            <Specimen />
          </section>

          <section aria-labelledby="stages-heading" className="border-t border-border py-12">
            <h2 id="stages-heading" className="font-serif text-2xl text-foreground">
              How a paper is processed
            </h2>
            <ol className="mt-6 grid gap-x-10 gap-y-8 sm:grid-cols-2 lg:grid-cols-4">
              {STAGES.map((stage, index) => (
                <li key={stage.name} className="border-t-2 border-foreground pt-3">
                  <p className="flex items-baseline gap-2 font-semibold text-foreground">
                    <span className="font-serif text-lg tabular-nums text-subtle">{index + 1}</span>
                    {stage.name}
                  </p>
                  <p className="mt-1 text-sm text-subtle">{stage.tool}</p>
                  <p className="mt-3 font-serif text-[17px] leading-snug text-foreground">{stage.gives}</p>
                </li>
              ))}
            </ol>
          </section>
        </main>

        <footer className="border-t border-border py-5 text-[13px] text-subtle">
          Language models make mistakes. Numbers the checks could not match to the paper are marked{" "}
          <span className="font-bold text-danger underline decoration-danger decoration-wavy underline-offset-[3px]">unverified</span>.
        </footer>
      </div>
    </div>
  );
}
