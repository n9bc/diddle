<script lang="ts">
  import { onMount, onDestroy } from "svelte";
  import { onCwTune, cwSetLock, type CwTuneFrame } from "$lib/tci";

  // Canvas internal resolution (CSS scales width to fit; height fixed).
  const H = 64;
  let canvas: HTMLCanvasElement;
  let ctx: CanvasRenderingContext2D | null = null;
  let unlisten: (() => void) | null = null;

  // Latest frame + a little UI mirror of the lock state for the readout.
  let frame = $state<CwTuneFrame | null>(null);
  let followMax = $state(false);

  // Map a frequency in [lo,hi] to an x in [0,width].
  function freqToX(hz: number, w: number, lo: number, hi: number): number {
    return ((hz - lo) / Math.max(1, hi - lo)) * w;
  }
  function xToFreq(x: number, w: number, lo: number, hi: number): number {
    return lo + (x / Math.max(1, w)) * (hi - lo);
  }

  function draw(f: CwTuneFrame) {
    if (!ctx) return;
    const w = canvas.width;
    ctx.clearRect(0, 0, w, H);
    ctx.fillStyle = "#0c0e10";
    ctx.fillRect(0, 0, w, H);

    // Spectrum bars.
    const n = f.bins.length;
    const bw = w / n;
    for (let i = 0; i < n; i++) {
      const v = Math.max(0, Math.min(1, f.bins[i]));
      const bh = v * (H - 10);
      ctx.fillStyle = `rgba(111, 178, 255, ${0.35 + 0.55 * v})`;
      ctx.fillRect(i * bw, H - bh, Math.max(1, bw - 0.5), bh);
    }

    // Target pitch (600 Hz) — where the decoder re-centers. Dashed green.
    const tx = freqToX(f.target_hz, w, f.lo_hz, f.hi_hz);
    ctx.strokeStyle = "rgba(74, 222, 128, 0.55)";
    ctx.setLineDash([3, 3]);
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(tx, 0);
    ctx.lineTo(tx, H);
    ctx.stroke();
    ctx.setLineDash([]);

    // Locked-tone marker (the signal being decoded) — bright amber triangle + line.
    const lx = freqToX(f.tone_hz, w, f.lo_hz, f.hi_hz);
    const present = f.level > 1e-4;
    ctx.strokeStyle = present ? "#fcd34d" : "#6b7176";
    ctx.fillStyle = present ? "#fcd34d" : "#6b7176";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(lx, 8);
    ctx.lineTo(lx, H);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(lx - 4, 0);
    ctx.lineTo(lx + 4, 0);
    ctx.lineTo(lx, 7);
    ctx.closePath();
    ctx.fill();

    // Frequency ticks.
    ctx.fillStyle = "#586069";
    ctx.font = "9px ui-monospace, monospace";
    for (let hz = 400; hz <= f.hi_hz; hz += 200) {
      const x = freqToX(hz, w, f.lo_hz, f.hi_hz);
      ctx.fillRect(x, H - 3, 1, 3);
      ctx.fillText(String(hz), Math.min(w - 18, x + 2), H - 5);
    }
  }

  function onFrame(f: CwTuneFrame) {
    frame = f;
    followMax = f.follow_max;
    // Size the backing store to the element once it's laid out.
    if (canvas && canvas.width !== canvas.clientWidth) {
      canvas.width = Math.max(200, canvas.clientWidth);
    }
    draw(f);
  }

  // Click a signal in the spectrum → Hold-lock the decoder onto that tone.
  function onClick(ev: MouseEvent) {
    if (!frame || !canvas) return;
    const rect = canvas.getBoundingClientRect();
    const x = ((ev.clientX - rect.left) / rect.width) * canvas.width;
    const hz = xToFreq(x, canvas.width, frame.lo_hz, frame.hi_hz);
    cwSetLock(false, hz).catch(() => {});
    followMax = false;
  }

  function setFollow(v: boolean) {
    followMax = v;
    // Hold keeps the current tone; Follow snaps to the loudest.
    cwSetLock(v, v ? undefined : frame?.tone_hz).catch(() => {});
  }

  onMount(async () => {
    ctx = canvas.getContext("2d");
    if (canvas) canvas.width = Math.max(200, canvas.clientWidth);
    unlisten = await onCwTune(onFrame);
  });
  onDestroy(() => unlisten?.());
</script>

<div class="cw-tune">
  <div class="row">
    <span class="lbl">tuning</span>
    <div class="seg" role="group" aria-label="CW lock mode">
      <button class="seg-btn" class:active={!followMax} onclick={() => setFollow(false)}
        title="Lock the signal you're on; ignore louder QRM (click a peak to switch)"
        >Hold</button
      >
      <button class="seg-btn" class:active={followMax} onclick={() => setFollow(true)}
        title="Always snap to the strongest signal in the passband">Follow max</button
      >
    </div>
    <span class="tone">
      {#if frame && frame.level > 1e-4}
        {Math.round(frame.tone_hz)} Hz
      {:else}
        <span class="dim">— no signal —</span>
      {/if}
    </span>
  </div>
  <canvas bind:this={canvas} height={H} onclick={onClick} title="Click a peak to lock onto it"
  ></canvas>
</div>

<style>
  .cw-tune {
    margin-top: 8px;
  }
  .row {
    display: flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 4px;
  }
  .lbl {
    font-size: 10px;
    text-transform: uppercase;
    letter-spacing: 1px;
    color: #8a949d;
  }
  .seg {
    display: inline-flex;
    border: 1px solid #262b30;
    border-radius: 4px;
    overflow: hidden;
  }
  .seg-btn {
    appearance: none;
    border: none;
    background: transparent;
    color: #8a949d;
    font-size: 10px;
    font-weight: 600;
    padding: 2px 8px;
    cursor: pointer;
    border-left: 1px solid #262b30;
  }
  .seg-btn:first-child {
    border-left: none;
  }
  .seg-btn:hover {
    color: #c5d1de;
  }
  .seg-btn.active {
    color: #07120a;
    background: #6fb2ff;
  }
  .tone {
    margin-left: auto;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 12px;
    color: #fcd34d;
  }
  .dim {
    color: #6b7176;
  }
  canvas {
    display: block;
    width: 100%;
    height: 64px;
    border: 1px solid #1f2429;
    border-radius: 4px;
    cursor: crosshair;
  }
</style>
