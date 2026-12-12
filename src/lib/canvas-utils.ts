/**
 * Shared canvas utilities used by canvas-chart, canvas-heatmap, and simulation components.
 */

/** Extract plain text from a string-or-object title (Plotly-compatible). */
export function extractText(v?: string | { text: string; font?: unknown }): string {
  if (!v) return '';
  if (typeof v === 'string') return v;
  return v.text || '';
}

/** Format a numeric axis label. */
export function fmtNum(v: number): string {
  if (v === 0) return '0';
  const abs = Math.abs(v);
  if (abs >= 1e6 || (abs < 0.01 && abs > 0)) return v.toExponential(1);
  if (abs >= 100) return v.toFixed(0);
  if (abs >= 1) return v.toFixed(1);
  return v.toPrecision(3);
}

/**
 * Set up a canvas for high-DPI rendering.
 * Returns the 2D context scaled to the device pixel ratio, or null if unavailable.
 */
export function setupCanvasDpi(
  canvas: HTMLCanvasElement,
  width: number,
  height: number,
): CanvasRenderingContext2D | null {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const pixelsX = Math.max(1, Math.round(width * dpr));
  const pixelsY = Math.max(1, Math.round(height * dpr));
  if (canvas.width !== pixelsX) canvas.width = pixelsX;
  if (canvas.height !== pixelsY) canvas.height = pixelsY;
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;
  ctx.setTransform(pixelsX / width, 0, 0, pixelsY / height, 0, 0);
  ctx.clearRect(0, 0, width, height);
  return ctx;
}

/** Round the spacing once. Rounding the span first can leave just one tick on a phone. */
export function linearTicks(min: number, max: number, target = 7): number[] {
  if (min === max) return [min];
  if (min > max) return linearTicks(max, min, target);

  const rawStep = (max - min) / Math.max(2, target - 1);
  const unit = 10 ** Math.floor(Math.log10(rawStep));
  const fraction = rawStep / unit;
  const step = unit * (fraction < 1.5 ? 1 : fraction < 3 ? 2 : fraction < 7 ? 5 : 10);
  if (!Number.isFinite(step) || !(step > 0) || min + step === min) return [min, max];

  const first = Math.ceil(min / step - 1e-10);
  const last = Math.floor(max / step + 1e-10);
  if (last <= first) return [min, max];
  return Array.from({ length: last - first + 1 }, (_, i) =>
    Number(((first + i) * step).toPrecision(12))
  );
}
