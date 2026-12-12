// What the note under an answer says about its faithfulness check. Ported from
// `VerificationNote` in frontend/components/cognisynth/sources.tsx, with the decision moved
// out of the JSX so it is tested. `verified` is true when every cited claim was checked and
// supported, false when something was flagged, null when something went unchecked (no
// citation, limit reached, checker unavailable).

import type { ChatMessage, UncheckedClaim, VerificationFlag } from "./messages";

export type VerificationView =
  | { kind: "none" }
  | { kind: "supported"; text: string }
  | { kind: "partial"; text: string; unchecked: UncheckedClaim[] }
  | { kind: "flagged"; text: string; flags: VerificationFlag[]; unchecked: UncheckedClaim[] };

export const plural = (n: number, word: string) => `${n} ${word}${n === 1 ? "" : "s"}`;

export const CLIP = 160;
export const clip = (text: string) => (text.length > CLIP ? `${text.slice(0, CLIP)}…` : text);

export function verificationView(
  message: Pick<ChatMessage, "verified" | "flags" | "unchecked" | "checks">,
): VerificationView {
  const { verified, flags = [], unchecked = [], checks } = message;
  if (verified === undefined) return { kind: "none" }; // v1 answers and old messages carry no verdict
  if (verified === true) {
    return {
      kind: "supported",
      text: checks
        ? `All ${plural(checks.claims, "sentence")} checked against their cited sources.`
        : "Every cited sentence was checked against its source.",
    };
  }
  if (verified === null && flags.length === 0) {
    // Answers saved before `checks` existed: null meant the checking model was unavailable.
    const text = !checks
      ? "Not verified: the checking model was unavailable."
      : checks.claims === 0
        ? "Not verified: the answer makes no claims that cite a source."
        : `Partly verified: ${checks.supported} of ${plural(checks.claims, "sentence")} checked and supported.`;
    return { kind: "partial", text, unchecked };
  }
  return { kind: "flagged", text: `${plural(flags.length, "sentence")} not supported by the cited source`, flags, unchecked };
}
