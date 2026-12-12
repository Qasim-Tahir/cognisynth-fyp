// The Presentations page state as a reducer, so every transition is unit-tested.
// Rules:
// - one profile at a time; changing it clears the versions and any deck of another profile, and
//   `versions` only ever holds the selected profile's (the API lists every profile's);
// - a deck on screen is always the selected paper's (actions.ts checks the identity);
// - `busy` says what is running; Generate / Regenerate / load-version are mutually exclusive.

import { reconcile, versionsForProfile, type Listing, type PresentationResult, type Profile, type VersionInfo } from "./model";

export type Busy = "listing" | "version" | "building" | "downloading" | null;

export interface PresentationState {
  profile: Profile;
  versions: VersionInfo[];
  result: PresentationResult | null;
  busy: Busy;
  /** The last failure (shown with role="alert" until dismissed or the next action starts). */
  error: unknown;
}

export type PresentationAction =
  | { type: "profile"; profile: Profile }
  | { type: "listing_loaded"; profile: Profile; listing: Listing }
  | { type: "listing_failed"; error: unknown }
  | { type: "started"; busy: Exclude<Busy, null> }
  | { type: "version_loaded"; result: PresentationResult }
  | { type: "generated"; result: PresentationResult; versions: VersionInfo[] | null }
  | { type: "failed"; error: unknown }
  | { type: "downloaded" }
  | { type: "dismiss_error" };

export function initialState(profile: Profile, result: PresentationResult | null): PresentationState {
  return { profile, versions: [], result, busy: "listing", error: null };
}

export function reducer(state: PresentationState, action: PresentationAction): PresentationState {
  switch (action.type) {
    case "profile": {
      if (action.profile === state.profile) return state;
      const keep = state.result?.plan.profile === action.profile ? state.result : null;
      return { ...state, profile: action.profile, versions: [], result: keep, busy: "listing", error: null };
    }
    case "listing_loaded": {
      if (action.profile !== state.profile) return state; // a late answer for a profile no longer selected
      return {
        ...state,
        versions: versionsForProfile(action.listing.versions, action.profile),
        result: reconcile(state.result, action.profile, action.listing),
        busy: null,
      };
    }
    case "listing_failed":
      return { ...state, busy: null, error: action.error };
    case "started":
      return { ...state, busy: action.busy, error: null };
    case "version_loaded":
      // A deck of another length (the profile changed meanwhile) is not shown under this one.
      if (action.result.plan.profile !== state.profile) return { ...state, busy: null };
      return { ...state, result: action.result, busy: null };
    case "generated":
      if (action.result.plan.profile !== state.profile) return { ...state, busy: null };
      return {
        ...state,
        result: action.result,
        // GET /api/presentations lists the versions of every profile; this page shows one.
        versions: action.versions ? versionsForProfile(action.versions, state.profile) : state.versions,
        busy: null,
      };
    case "failed":
      return { ...state, busy: null, error: action.error };
    case "downloaded":
      return { ...state, busy: null };
    case "dismiss_error":
      return { ...state, error: null };
  }
}

/** Counts requests so an answer that arrives after a newer request started is dropped. */
export class RequestGate {
  private latest = 0;

  begin(): number {
    return ++this.latest;
  }

  isCurrent(token: number): boolean {
    return token === this.latest;
  }
}
