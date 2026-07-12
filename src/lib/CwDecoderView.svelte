<script lang="ts">
  import { onMount, onDestroy } from "svelte";
  import { onCwText, scpCorrect } from "$lib/tci";
  import { entryBus } from "$lib/entry.svelte";
  import { cluster } from "$lib/cluster.svelte";
  import CwTuningScope from "$lib/CwTuningScope.svelte";

  // The Rust decoder emits the full text of the current rolling ~6 s window each
  // pass, so consecutive emits overlap heavily. We stitch them into one growing
  // transcript by appending only the non-overlapping tail of each new window.
  let transcript = $state("");
  let live = $state("");
  let lastWin = "";
  let scrollEl: HTMLDivElement | undefined;
  let autoScroll = $state(true);
  let unlisten: (() => void) | null = null;

  const HARD_CHAR_CAP = 200_000;
  const CALL_RE = /^([A-Z0-9]{1,3}\/)?[A-Z]{1,2}\d{1,3}[A-Z]{1,4}(\/[A-Z0-9]{1,3})?$/;
  const MARKERS = new Set([
    "CQ", "DE", "TEST", "QRZ", "TU", "73", "88", "599", "5NN", "5N",
    "K", "KN", "SK", "AGN", "PSE", "NR", "R",
  ]);

  /// Return the part of `cur` not already present as an overlapping suffix of
  /// `prev` — so the sliding window stitches into a continuous transcript.
  function newTail(prev: string, cur: string): string {
    if (!prev) return cur;
    const max = Math.min(prev.length, cur.length);
    for (let k = max; k > 0; k--) {
      if (prev.slice(prev.length - k) === cur.slice(0, k)) return cur.slice(k);
    }
    return prev.endsWith(" ") || cur.startsWith(" ") ? cur : " " + cur;
  }

  function onText(w: string) {
    live = w;
    const tail = newTail(lastWin, w);
    if (tail) {
      transcript += tail;
      if (transcript.length > HARD_CHAR_CAP) {
        transcript = transcript.slice(transcript.length - HARD_CHAR_CAP);
      }
    }
    lastWin = w;
    if (autoScroll) {
      queueMicrotask(() => {
        if (scrollEl) scrollEl.scrollTop = scrollEl.scrollHeight;
      });
    }
  }

  type Seg = { s: string; call?: string };
  const TOKEN_RE = /[A-Z0-9/]+/g;

  function isCall(tok: string): boolean {
    const c = tok.toUpperCase();
    return c.length >= 3 && CALL_RE.test(c) && !MARKERS.has(c);
  }

  function segments(text: string): Seg[] {
    const segs: Seg[] = [];
    let last = 0;
    let m: RegExpExecArray | null;
    TOKEN_RE.lastIndex = 0;
    while ((m = TOKEN_RE.exec(text)) !== null) {
      if (!isCall(m[0])) continue;
      if (m.index > last) segs.push({ s: text.slice(last, m.index) });
      segs.push({ s: m[0], call: m[0].toUpperCase() });
      last = m.index + m[0].length;
    }
    if (last < text.length) segs.push({ s: text.slice(last) });
    return segs;
  }

  let segs = $derived(segments(transcript));

  // SCP + cluster callsign correction. Each detected call is looked up once and
  // cached: undefined = pending, null = no confident match, string = the real
  // call (== token if it was already exact, != token if snapped). Cluster spots
  // break ties when several real calls are within one edit.
  let corrections = $state<Record<string, string | null | undefined>>({});
  function clusterCalls(): string[] {
    try {
      return (cluster.spots ?? [])
        .map((s: { dx_call?: string }) => (s.dx_call ?? "").toUpperCase())
        .filter(Boolean);
    } catch {
      return [];
    }
  }
  function ensureCorrection(call: string) {
    if (call in corrections) return;
    corrections[call] = undefined; // pending
    scpCorrect(call, clusterCalls())
      .then((r) => (corrections[call] = r))
      .catch(() => (corrections[call] = null));
  }
  $effect(() => {
    for (const s of segs) if (s.call) ensureCorrection(s.call);
  });

  function onScroll() {
    if (!scrollEl) return;
    const dist = scrollEl.scrollHeight - scrollEl.scrollTop - scrollEl.clientHeight;
    autoScroll = dist < 8;
  }

  function clear() {
    transcript = "";
    live = "";
    lastWin = "";
  }

  onMount(async () => {
    unlisten = await onCwText(onText);
  });
  onDestroy(() => unlisten?.());
</script>

<section class="panel">
  <header>
    <h2>CW decoder <span class="badge">DeepFist</span></h2>
    <div class="meta">
      <button class="ghost" onclick={clear}>clear</button>
    </div>
  </header>
  <div
    class="rx-text"
    bind:this={scrollEl}
    onscroll={onScroll}
    >{#each segs as seg}{#if seg.call}{@const corr = corrections[seg.call]}<button
          class="call-chip"
          class:validated={corr === seg.call}
          class:corrected={typeof corr === "string" && corr !== seg.call}
          title={typeof corr === "string" && corr !== seg.call
            ? `corrected from ${seg.s} — click to load ${corr}`
            : corr === seg.call
              ? `SCP-confirmed — click to load ${corr}`
              : `Load ${seg.call} into the entry form`}
          onclick={() => entryBus.setCall(typeof corr === "string" ? corr : seg.call!)}
          >{typeof corr === "string" ? corr : seg.s}</button
        >{:else}<span>{seg.s}</span>{/if}{/each}{#if segs.length === 0}<span class="dim"
        >waiting for CW…</span
      >{/if}</div
  >
  <div class="live" title="Current rolling-window decode">{live || " "}</div>
  <CwTuningScope />
</section>

<style>
  .panel {
    background: #181c1f;
    border: 1px solid #262b30;
    border-radius: 8px;
    padding: 12px 16px;
    margin-bottom: 12px;
  }
  header {
    display: flex;
    align-items: center;
    gap: 14px;
    margin-bottom: 8px;
  }
  h2 {
    margin: 0;
    font-size: 12px;
    text-transform: uppercase;
    letter-spacing: 1px;
    color: #8a949d;
    font-weight: 600;
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .badge {
    font-size: 9px;
    letter-spacing: 1px;
    color: #07120a;
    background: #4ade80;
    padding: 1px 5px;
    border-radius: 8px;
  }
  .meta {
    margin-left: auto;
  }
  button.ghost {
    background: transparent;
    border: 1px solid #3a4452;
    color: #8a949d;
    padding: 3px 10px;
    border-radius: 3px;
    cursor: pointer;
    font-size: 11px;
  }
  button.ghost:hover {
    border-color: #5a6573;
    color: #c5d1de;
  }
  .rx-text {
    box-sizing: border-box;
    width: 100%;
    background: #0c0e10;
    border: 1px solid #1f2429;
    border-radius: 4px;
    height: 160px;
    resize: vertical;
    overflow-y: auto;
    padding: 8px 12px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 15px;
    color: #c5d1de;
    line-height: 1.5;
    white-space: pre-wrap;
    word-break: break-word;
  }
  .live {
    margin-top: 6px;
    padding: 4px 12px;
    background: #10161b;
    border: 1px solid #1f2429;
    border-radius: 4px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 13px;
    color: #6fb2ff;
    white-space: pre-wrap;
    word-break: break-word;
  }
  .dim {
    color: #6b7176;
  }
  .call-chip {
    display: inline;
    font: inherit;
    color: #7ef0a8;
    background: rgba(74, 222, 128, 0.16);
    border: none;
    border-radius: 2px;
    padding: 0 1px;
    cursor: pointer;
  }
  .call-chip:hover,
  .call-chip:focus-visible {
    background: #4ade80;
    color: #07120a;
    outline: none;
  }
  /* Exact SCP hit — a known real call. */
  .call-chip.validated {
    color: #7ef0a8;
    background: rgba(74, 222, 128, 0.28);
    font-weight: 600;
  }
  /* Snapped from a garbled decode to a real SCP call (cluster-tie-broken). */
  .call-chip.corrected {
    color: #fcd34d;
    background: rgba(251, 191, 36, 0.18);
    border-bottom: 1px dotted #fcd34d;
  }
  .call-chip.corrected:hover,
  .call-chip.corrected:focus-visible {
    background: #fcd34d;
    color: #1a1400;
  }
</style>
