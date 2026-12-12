"use client";

// Wires the Presentations reducer (state.ts) to the selected paper: loads the saved decks of
// the chosen profile with GET, remembers the choice for this run (profile + saved version id in
// run-scoped storage, a few bytes; the deck itself is re-read with GET), and exposes the user's
// actions. Generate / Regenerate are the only POSTs, and only run from a click.

import { useCallback, useEffect, useMemo, useReducer, useRef, useState } from "react";

import { usePaper } from "@/context/paper-context";
import { StaleRunError } from "@/lib/api";
import { downloadUrl } from "@/lib/download";
import { paperFilename } from "@/lib/filenames";
import { readRunValue, writeRunValue } from "@/lib/run-storage";

import { downloadPath, generateDeck, loadProfile, loadVersion } from "./actions";
import { DEFAULT_PROFILE, STORAGE_NAME, readStored, toStored, versionToRestore, type Profile } from "./model";
import { RequestGate, initialState, reducer } from "./state";

export function usePresentations() {
  const { runId, identity: selected, paper, fetchRun } = usePaper();
  // The store may hand out a new identity object for the same run; only its two strings matter.
  const runIdent = selected?.run_id;
  const sha = selected?.paper_sha256;
  const identity = useMemo(() => (runIdent && sha ? { run_id: runIdent, paper_sha256: sha } : null), [runIdent, sha]);

  // What this run remembered. Kept until the user acts, so the first listing can restore the version.
  const [stored] = useState(() => (runId ? readStored(readRunValue<unknown>(runId, STORAGE_NAME)) : null));
  const remembered = useRef(stored);
  const lastWritten = useRef(JSON.stringify(stored));
  const [state, dispatch] = useReducer(reducer, undefined, () => initialState(stored?.profile ?? DEFAULT_PROFILE, null));
  const [gate] = useState(() => new RequestGate());
  const [reload, setReload] = useState(0);
  const { profile, result, busy } = state;

  // A listing must never invalidate a deck that is being generated.
  const building = useRef(false);
  useEffect(() => {
    building.current = busy === "building";
  }, [busy]);

  // Saved decks of the chosen profile (GET only; never generates). The remembered version, when it
  // differs from the newest, is loaded before the listing is applied, so it never flashes the newest.
  useEffect(() => {
    if (building.current) return;
    const token = gate.begin();
    (async () => {
      const listing = await loadProfile(fetchRun, identity, profile);
      const want = versionToRestore(remembered.current, profile, listing);
      if (want) {
        try {
          const deck = await loadVersion(fetchRun, identity, want);
          if (gate.isCurrent(token)) dispatch({ type: "version_loaded", result: deck });
        } catch (error) {
          if (error instanceof StaleRunError) throw error;
          // The remembered version can't be read: fall back to the newest saved deck.
        }
      }
      if (gate.isCurrent(token)) {
        remembered.current = null;
        dispatch({ type: "listing_loaded", profile, listing });
      }
    })().catch((error: unknown) => {
      if (gate.isCurrent(token) && !(error instanceof StaleRunError)) dispatch({ type: "listing_failed", error });
    });
  }, [gate, fetchRun, identity, profile, reload]);

  // Remember the profile and the shown version, only when either changes. Not while the first
  // listing is pending: the stored version has not been restored yet.
  const version = result && result.plan.profile === profile ? result.version : null;
  const listing = busy === "listing";
  useEffect(() => {
    if (!runId || listing) return;
    const value = JSON.stringify(toStored(profile, version));
    if (value === lastWritten.current) return;
    lastWritten.current = value;
    writeRunValue(runId, STORAGE_NAME, JSON.parse(value));
  }, [runId, profile, version, listing]);

  const selectProfile = useCallback((next: Profile) => {
    remembered.current = null;
    dispatch({ type: "profile", profile: next });
  }, []);

  const reloadSaved = useCallback(() => {
    dispatch({ type: "started", busy: "listing" });
    setReload((n) => n + 1);
  }, []);

  const chooseVersion = useCallback(
    (picked: string) => {
      remembered.current = null;
      const token = gate.begin();
      dispatch({ type: "started", busy: "version" });
      loadVersion(fetchRun, identity, picked).then(
        (deck) => {
          if (gate.isCurrent(token)) dispatch({ type: "version_loaded", result: deck });
        },
        (error: unknown) => {
          if (gate.isCurrent(token) && !(error instanceof StaleRunError)) dispatch({ type: "failed", error });
        },
      );
    },
    [gate, fetchRun, identity],
  );

  const generate = useCallback(
    (regenerate: boolean) => {
      remembered.current = null;
      const token = gate.begin();
      dispatch({ type: "started", busy: "building" });
      generateDeck(fetchRun, identity, profile, regenerate).then(
        (generated) => {
          if (gate.isCurrent(token)) dispatch({ type: "generated", result: generated.result, versions: generated.versions });
        },
        (error: unknown) => {
          if (gate.isCurrent(token) && !(error instanceof StaleRunError)) dispatch({ type: "failed", error });
        },
      );
    },
    [gate, fetchRun, identity, profile],
  );

  const download = useCallback(() => {
    if (!result || !identity) return;
    dispatch({ type: "started", busy: "downloading" });
    downloadUrl(downloadPath(result.version), paperFilename(paper, `slides ${result.plan.profile}`, "pptx"), identity).then(
      () => dispatch({ type: "downloaded" }),
      (error: unknown) => dispatch({ type: "failed", error }),
    );
  }, [result, identity, paper]);

  const dismissError = useCallback(() => dispatch({ type: "dismiss_error" }), []);

  return { state, selectProfile, reloadSaved, chooseVersion, generate, download, dismissError };
}
