"use client";

import React from 'react';
import { type CanvasTheme, getCanvasTheme, plotColor } from '@/lib/canvas-theme';
import { useCanvasTheme } from '@/lib/use-theme';
import { extractText, fmtNum } from '@/lib/canvas-utils';
import { useSimulationFullscreen } from '@/lib/simulation-fullscreen-context';
import { useIsInsideMain } from '@/components/ui/simulation-main';
import { useCanvasPlot } from '@/lib/use-canvas-plot';

// ── Types (Plotly-compatible for easy migration) ───────────────────────

interface TraceLine {
  color?: string;
  width?: number;
  dash?: 'solid' | 'dash' | 'dot' | 'dashdot' | string;
}

interface TraceMarker {
  color?: string | string[] | number[];
  size?: number;
  symbol?: string;
  opacity?: number;
  colorscale?: string;
  line?: { width?: number; color?: string };
}

export interface ChartTrace {
  x?: number[] | string[];
  y?: number[];
  type?: 'scatter' | 'histogram' | 'bar' | (string & Record<never, never>);
  mode?: 'lines' | 'markers' | 'lines+markers' | 'text' | 'markers+text' | (string & Record<never, never>);
  line?: TraceLine;
  marker?: TraceMarker;
  fill?: 'tozeroy' | 'tonexty' | 'toself' | (string & Record<never, never>);
  fillcolor?: string;
  name?: string;
  nbinsx?: number;
  text?: string[];
  textposition?: string;
  orientation?: 'v' | 'h';
  opacity?: number;
  hoverinfo?: string;
  showlegend?: boolean;
  width?: number | number[];
  [key: string]: unknown;
}

interface AxisTitle {
  text: string;
  font?: { size?: number; color?: string };
}

interface AxisConfig {
  title?: string | AxisTitle;
  type?: 'linear' | 'log' | '-';
  range?: number[];
  tickvals?: number[];
  ticktext?: (string | number)[];
  showgrid?: boolean;
  zeroline?: boolean;
  dtick?: number;
  [key: string]: unknown;
}

interface ShapeConfig {
  type?: 'line' | 'rect';
  x0?: number;
  x1?: number;
  y0?: number | string;
  y1?: number | string;
  xref?: string;
  yref?: string;
  line?: { color?: string; width?: number; dash?: string };
}

export interface ChartLayout {
  title?: string | { text: string; font?: { size?: number; color?: string } };
  xaxis?: AxisConfig;
  yaxis?: AxisConfig;
  xaxis2?: AxisConfig;
  yaxis2?: AxisConfig;
  showlegend?: boolean;
  shapes?: ShapeConfig[];
  barmode?: 'group' | 'stack' | 'overlay';
  bargap?: number;
  margin?: { t?: number; r?: number; b?: number; l?: number };
  annotations?: Record<string, unknown>[];
  [key: string]: unknown;
}

export interface CanvasChartProps {
  data: ChartTrace[];
  layout?: ChartLayout;
  style?: React.CSSProperties;
}

// ── Theme ──────────────────────────────────────────────────────────────

function traceColor(theme: CanvasTheme, trace: ChartTrace, index: number) {
  return plotColor(theme, typeof trace.marker?.color === 'string' ? trace.marker.color : trace.line?.color, index);
}

// ── Utility ────────────────────────────────────────────────────────────

function niceNum(range: number, round: boolean): number {
  const exp = Math.floor(Math.log10(range));
  const frac = range / Math.pow(10, exp);
  let nice: number;
  if (round) {
    nice = frac < 1.5 ? 1 : frac < 3 ? 2 : frac < 7 ? 5 : 10;
  } else {
    nice = frac <= 1 ? 1 : frac <= 2 ? 2 : frac <= 5 ? 5 : 10;
  }
  return nice * Math.pow(10, exp);
}

function genTicks(min: number, max: number, maxTicks = 7): number[] {
  if (min === max) return [min];
  if (min > max) return genTicks(max, min, maxTicks);
  const range = niceNum(max - min, false);
  const step = niceNum(range / (maxTicks - 1), true);
  if (!(step > 0) || min + step === min) return [min, max];
  const start = Math.floor(min / step) * step;
  const ticks: number[] = [];
  for (let t = start; t <= max + step * 0.01; t += step) {
    if (t >= min - step * 0.01 && t <= max + step * 0.01) {
      ticks.push(parseFloat(t.toPrecision(12)));
    }
  }
  return ticks;
}

function genLogTicks(min: number, max: number): number[] {
  if (!(min > 0) || !Number.isFinite(max)) return [];
  const logMin = Math.floor(Math.log10(min));
  const logMax = Math.ceil(Math.log10(max));
  const ticks: number[] = [];
  for (let e = logMin; e <= logMax; e++) ticks.push(Math.pow(10, e));
  return ticks;
}

function fmtLogNum(v: number): string {
  const exp = Math.round(Math.log10(v));
  if (exp === 0) return '1';
  if (exp === 1) return '10';
  return `10^${exp}`;
}

function setDash(ctx: CanvasRenderingContext2D, dash?: string) {
  switch (dash) {
    case 'dash':
      ctx.setLineDash([8, 4]);
      break;
    case 'dot':
      ctx.setLineDash([2, 4]);
      break;
    case 'dashdot':
      ctx.setLineDash([8, 4, 2, 4]);
      break;
    default:
      ctx.setLineDash([]);
  }
}

function hexToRgba(hex: string, alpha: number): string {
  if (!/^#[a-f0-9]{6}$/i.test(hex)) return hex;
  const r = parseInt(hex.slice(1, 3), 16);
  const g = parseInt(hex.slice(3, 5), 16);
  const b = parseInt(hex.slice(5, 7), 16);
  return `rgba(${r},${g},${b},${alpha})`;
}

// Bounded min/max over an array (spreads like Math.min(...arr) overflow the
// call stack on large arrays).
function arrMin(arr: number[]): number {
  let m = Infinity;
  for (let i = 0; i < arr.length; i++) if (arr[i] < m) m = arr[i];
  return m;
}

function arrMax(arr: number[]): number {
  let m = -Infinity;
  for (let i = 0; i < arr.length; i++) if (arr[i] > m) m = arr[i];
  return m;
}

// ── Histogram binning ──────────────────────────────────────────────────

function histBins(values: number[], nbins: number): { edges: number[]; counts: number[] } {
  const min = arrMin(values);
  const max = arrMax(values);
  const range = max - min || 1;
  const step = range / nbins;
  const edges: number[] = [];
  const counts = new Array(nbins).fill(0);
  for (let i = 0; i <= nbins; i++) edges.push(min + i * step);
  for (const v of values) {
    let bin = Math.floor((v - min) / step);
    if (bin >= nbins) bin = nbins - 1;
    if (bin < 0) bin = 0;
    counts[bin]++;
  }
  return { edges, counts };
}

// ── Main draw ──────────────────────────────────────────────────────────

function draw(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  data: ChartTrace[],
  layout?: ChartLayout,
) {
  const THEME = getCanvasTheme();
  const mg = {
    t: Math.max(layout?.title ? 30 : 10, layout?.margin?.t ?? 36),
    r: Math.max(18, layout?.margin?.r ?? 22),
    b: Math.max(layout?.xaxis?.title ? 44 : 24, layout?.margin?.b ?? 46),
    l: Math.max(layout?.yaxis?.title ? 56 : 38, layout?.margin?.l ?? 60),
  };
  const pw = w - mg.l - mg.r;
  const ph = h - mg.t - mg.b;
  if (pw <= 0 || ph <= 0) return;

  const xLog = layout?.xaxis?.type === 'log';
  const yLog = layout?.yaxis?.type === 'log';

  // ── Collect all data points to find range ────────────────────────
  let allX: number[] = [];
  let allY: number[] = [];
  const processedTraces: Array<{
    trace: ChartTrace;
    xs: number[];
    ys: number[];
    isHist: boolean;
    histData?: { edges: number[]; counts: number[] };
    isBar: boolean;
  }> = [];

  // Categorical bars share positions even when a series omits a category.
  const categories = new Map<string, number>();
  for (const trace of data) {
    const isHist = trace.type === 'histogram';
    const isBar = trace.type === 'bar';

    if (isHist) {
      const vals = (trace.x as number[]) || trace.y;
      const nbins = trace.nbinsx || 20;
      const hd = histBins(vals, nbins);
      const xs = hd.edges.slice(0, -1).map((e, i) => (e + hd.edges[i + 1]) / 2);
      // Normalize to probability density if requested
      let ys = hd.counts;
      if ((trace as Record<string, unknown>).histnorm === 'probability density') {
        const n = vals.length;
        ys = hd.counts.map((c, i) => {
          const binW = hd.edges[i + 1] - hd.edges[i];
          return binW > 0 ? c / (n * binW) : 0;
        });
        hd.counts = ys;
      }
      allX.push(...hd.edges);
      allY.push(0, ...ys);
      processedTraces.push({ trace, xs, ys, isHist: true, histData: hd, isBar: false });
    } else if (isBar) {
      const ys = trace.y || [];
      const xs = trace.x?.map(x => {
        if (typeof x === 'number') return x;
        if (!categories.has(x)) categories.set(x, categories.size);
        return categories.get(x)!;
      }) ?? ys.map((_, i) => i);
      allX.push(...xs);
      if (xs.length > 1 && !xLog) {
        const halfBin = Math.abs(xs[1] - xs[0]) / 2;
        allX.push(arrMin(xs) - halfBin, arrMax(xs) + halfBin);
      }
      allY.push(0, ...ys);
      processedTraces.push({ trace, xs, ys, isHist: false, isBar: true });
    } else {
      const ys = trace.y || [];
      const xs = (trace.x as number[]) || ys.map((_, i) => i);
      allX.push(...xs);
      allY.push(...ys);
      if (trace.fill === 'tozeroy') allY.push(0);
      processedTraces.push({ trace, xs, ys, isHist: false, isBar: false });
    }
  }

  // Filter out non-finite for range
  allX = allX.filter(v => isFinite(v) && (!xLog || v > 0));
  allY = allY.filter(v => isFinite(v) && (!yLog || v > 0));

  if (allX.length === 0 || allY.length === 0) return;

  let xMin = layout?.xaxis?.range?.[0] ?? arrMin(allX);
  let xMax = layout?.xaxis?.range?.[1] ?? arrMax(allX);
  let yMin = layout?.yaxis?.range?.[0] ?? arrMin(allY);
  let yMax = layout?.yaxis?.range?.[1] ?? arrMax(allY);

  // Add padding (log axes use log-scale padding to avoid pushing min to ~0)
  if (!layout?.xaxis?.range) {
    if (xLog) {
      const logMin = Math.log10(xMin);
      const logMax = Math.log10(xMax);
      const logPad = (logMax - logMin) * 0.05 || 0.5;
      xMin = Math.pow(10, logMin - logPad);
      xMax = Math.pow(10, logMax + logPad);
    } else {
      const xPad = (xMax - xMin) * 0.04 || 1;
      xMin -= xPad;
      xMax += xPad;
    }
  }
  if (!layout?.yaxis?.range) {
    if (yLog) {
      const logMin = Math.log10(yMin);
      const logMax = Math.log10(yMax);
      const logPad = (logMax - logMin) * 0.05 || 0.5;
      yMin = Math.pow(10, logMin - logPad);
      yMax = Math.pow(10, logMax + logPad);
    } else {
      const yPad = (yMax - yMin) * 0.06 || 1;
      yMin -= yPad;
      yMax += yPad;
    }
  }

  if (xLog && xMin <= 0) xMin = arrMin(allX);
  if (yLog && yMin <= 0) yMin = arrMin(allY);
  if (xLog && xMax <= xMin) xMax = xMin * 10;
  if (yLog && yMax <= yMin) yMax = yMin * 10;

  const equalScale = layout?.yaxis?.scaleanchor === 'x' || layout?.xaxis?.scaleanchor === 'y';
  if (equalScale && !xLog && !yLog) {
    const unitsPerPixel = Math.max((xMax - xMin) / pw, (yMax - yMin) / ph);
    const xMid = (xMin + xMax) / 2;
    const yMid = (yMin + yMax) / 2;
    xMin = xMid - unitsPerPixel * pw / 2;
    xMax = xMid + unitsPerPixel * pw / 2;
    yMin = yMid - unitsPerPixel * ph / 2;
    yMax = yMid + unitsPerPixel * ph / 2;
  }

  // ── Mapping functions ────────────────────────────────────────────
  const mapX = (v: number) => {
    if (xLog) return mg.l + ((Math.log10(v) - Math.log10(xMin)) / (Math.log10(xMax) - Math.log10(xMin))) * pw;
    return mg.l + ((v - xMin) / (xMax - xMin)) * pw;
  };
  const mapY = (v: number) => {
    if (yLog) return mg.t + ph - ((Math.log10(v) - Math.log10(yMin)) / (Math.log10(yMax) - Math.log10(yMin))) * ph;
    return mg.t + ph - ((v - yMin) / (yMax - yMin)) * ph;
  };

  // ── Background ───────────────────────────────────────────────────
  ctx.fillStyle = THEME.bg;
  ctx.fillRect(mg.l, mg.t, pw, ph);

  // ── Grid ─────────────────────────────────────────────────────────
  const xTickCount = Math.max(3, Math.min(7, Math.floor(pw / 58)));
  const categoryLabels = Array.from(categories.keys());
  const xTicks = layout?.xaxis?.tickvals ?? (categories.size ? Array.from(categories.values())
    : xLog ? genLogTicks(xMin, xMax) : genTicks(xMin, xMax, xTickCount));
  const yTicks = layout?.yaxis?.tickvals ?? (yLog ? genLogTicks(yMin, yMax) : genTicks(yMin, yMax));

  ctx.strokeStyle = THEME.grid;
  ctx.lineWidth = 0.75;
  ctx.setLineDash([]);
  for (const t of xTicks) {
    const px = mapX(t);
    if (layout?.xaxis?.showgrid !== false && px >= mg.l && px <= mg.l + pw) {
      ctx.beginPath(); ctx.moveTo(px, mg.t); ctx.lineTo(px, mg.t + ph); ctx.stroke();
    }
  }
  for (const t of yTicks) {
    const py = mapY(t);
    if (layout?.yaxis?.showgrid !== false && py >= mg.t && py <= mg.t + ph) {
      ctx.beginPath(); ctx.moveTo(mg.l, py); ctx.lineTo(mg.l + pw, py); ctx.stroke();
    }
  }

  // ── Draw traces ──────────────────────────────────────────────────
  ctx.save();
  ctx.beginPath();
  ctx.rect(mg.l, mg.t, pw, ph);
  ctx.clip();

  const barTraces = processedTraces.filter(p => p.isHist || p.isBar);
  const barCount = barTraces.length;
  const barMode = layout?.barmode || 'group';
  let barGroupIdx = 0;

  for (let ti = 0; ti < processedTraces.length; ti++) {
    const { trace, xs, ys, isHist, histData, isBar } = processedTraces[ti];
    const color = traceColor(THEME, trace, ti);
    const lineWidth = trace.line?.width ?? 2;
    const mode = trace.mode || (isHist || isBar ? '' : 'lines');

    // Histogram bars
    if (isHist && histData) {
      ctx.fillStyle = hexToRgba(color, trace.opacity ?? 0.75);
      ctx.strokeStyle = hexToRgba(color, 0.9);
      ctx.lineWidth = 1;
      const gap = layout?.bargap ?? 0.05;
      for (let i = 0; i < histData.counts.length; i++) {
        const left = mapX(histData.edges[i]);
        const right = mapX(histData.edges[i + 1]);
        const top = mapY(histData.counts[i]);
        const bottom = mapY(yLog ? yMin : 0);
        if (![left, right, top, bottom].every(Number.isFinite)) continue;
        const gapPx = (right - left) * gap;
        ctx.fillRect(left + gapPx, top, right - left - 2 * gapPx, bottom - top);
        ctx.strokeRect(left + gapPx, top, right - left - 2 * gapPx, bottom - top);
      }
      barGroupIdx++;
      continue;
    }

    // Bar chart
    if (isBar) {
      ctx.lineWidth = 1;
      const totalBarWidth = pw / Math.max(xs.length, 1) * 0.7;
      const singleBarWidth = barMode === 'group' ? totalBarWidth / Math.max(barCount, 1) : totalBarWidth;
      const offset = barMode === 'group' ? (barGroupIdx - (barCount - 1) / 2) * singleBarWidth : 0;
      for (let i = 0; i < xs.length; i++) {
        const swatch = Array.isArray(trace.marker?.color) ? trace.marker.color[i] : undefined;
        const ink = typeof swatch === 'string' ? plotColor(THEME, swatch) : color;
        ctx.fillStyle = hexToRgba(ink, trace.opacity ?? 0.75);
        ctx.strokeStyle = hexToRgba(ink, 0.9);
        const cx = mapX(xs[i]);
        const top = mapY(ys[i]);
        const bottom = mapY(yLog ? yMin : 0);
        if (![cx, top, bottom].every(Number.isFinite)) continue;
        ctx.fillRect(cx - singleBarWidth / 2 + offset, top, singleBarWidth * 0.9, bottom - top);
        ctx.strokeRect(cx - singleBarWidth / 2 + offset, top, singleBarWidth * 0.9, bottom - top);
      }
      barGroupIdx++;
      continue;
    }

    if (trace.fill === 'toself' && xs.length) {
      ctx.fillStyle = trace.fillcolor || hexToRgba(color, 0.15);
      ctx.beginPath();
      xs.forEach((x, i) => ctx.lineTo(mapX(x), mapY(ys[i])));
      ctx.closePath();
      ctx.fill();
    }

    // Fill under curve
    if (trace.fill === 'tozeroy' && xs.length > 0) {
      const fillColor = trace.fillcolor || hexToRgba(color, 0.15);
      ctx.fillStyle = fillColor;
      ctx.beginPath();
      ctx.moveTo(mapX(xs[0]), mapY(yLog ? yMin : 0));
      for (let i = 0; i < xs.length; i++) {
        if (isFinite(xs[i]) && isFinite(ys[i])) ctx.lineTo(mapX(xs[i]), mapY(ys[i]));
      }
      ctx.lineTo(mapX(xs[xs.length - 1]), mapY(yLog ? yMin : 0));
      ctx.closePath();
      ctx.fill();
    }

    if (trace.fill === 'tonexty' && ti > 0) {
      const prev = processedTraces[ti - 1];
      const fillColor = trace.fillcolor || hexToRgba(color, 0.15);
      ctx.fillStyle = fillColor;
      ctx.beginPath();
      for (let i = 0; i < xs.length; i++) {
        if (isFinite(xs[i]) && isFinite(ys[i])) {
          if (i === 0) ctx.moveTo(mapX(xs[i]), mapY(ys[i]));
          else ctx.lineTo(mapX(xs[i]), mapY(ys[i]));
        }
      }
      for (let i = prev.xs.length - 1; i >= 0; i--) {
        if (isFinite(prev.xs[i]) && isFinite(prev.ys[i])) {
          ctx.lineTo(mapX(prev.xs[i]), mapY(prev.ys[i]));
        }
      }
      ctx.closePath();
      ctx.fill();
    }

    // Lines
    if (mode.includes('lines')) {
      ctx.strokeStyle = trace.line?.color ? plotColor(THEME, trace.line.color) : color;
      ctx.lineWidth = lineWidth;
      ctx.lineJoin = 'round';
      setDash(ctx, trace.line?.dash);
      ctx.beginPath();
      let started = false;
      for (let i = 0; i < xs.length; i++) {
        const px = mapX(xs[i]);
        const py = mapY(ys[i]);
        if (!isFinite(px) || !isFinite(py)) { started = false; continue; }
        if (!started) { ctx.moveTo(px, py); started = true; }
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // Markers
    if (mode.includes('markers')) {
      const mSize = trace.marker?.size ?? 4;
      const mColors = Array.isArray(trace.marker?.color) ? trace.marker.color : null;
      const numeric = typeof mColors?.[0] === 'number' ? mColors as number[] : [];
      const ramp = numeric.length ? THEME.series.slice(0, 3).map(ink =>
        [1, 3, 5].map(offset => parseInt(ink.slice(offset, offset + 2), 16))
      ) : [];
      const lo = arrMin(numeric);
      const span = arrMax(numeric) - lo || 1;
      ctx.save();
      ctx.globalAlpha = trace.marker?.opacity ?? trace.opacity ?? 1;
      for (let i = 0; i < xs.length; i++) {
        const px = mapX(xs[i]);
        const py = mapY(ys[i]);
        if (!isFinite(px) || !isFinite(py)) continue;
        const mc = mColors ? mColors[i] : null;
        if (typeof mc === 'number' && Number.isFinite(mc)) {
          const t = 2 * (mc - lo) / span;
          const i = t < 1 ? 0 : 1;
          const rgb = ramp[i].map((v, j) => Math.round(v + (ramp[i + 1][j] - v) * (t - i)));
          ctx.fillStyle = 'rgb(' + rgb.join(',') + ')';
        } else {
          ctx.fillStyle = typeof mc === 'string' ? plotColor(THEME, mc) : color;
        }
        ctx.beginPath();
        if (trace.marker?.symbol === 'square') ctx.rect(px - mSize / 2, py - mSize / 2, mSize, mSize);
        else ctx.arc(px, py, mSize / 2, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();
    }

    // Keep annotations inside the plot. Dense sweeps can have many markers
    // only a few pixels apart, so only label points with room for the text.
    if (mode.includes('text') && trace.text) {
      const placed: { left: number; right: number; y: number }[] = [];
      const position = trace.textposition ?? 'top center';
      const gap = mode.includes('markers') ? (trace.marker?.size ?? 4) / 2 + 3 : 4;
      ctx.fillStyle = THEME.textStrong;
      ctx.font = THEME.fontSmall;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      for (let i = 0; i < xs.length; i++) {
        const label = trace.text[i];
        const px = mapX(xs[i]);
        const py = mapY(ys[i]);
        if (!label || !(px >= mg.l && px <= mg.l + pw && py >= mg.t && py <= mg.t + ph)) continue;
        const width = ctx.measureText(label).width;
        const x = position.endsWith('right') ? px + gap
          : position.endsWith('left') ? px - width - gap : px - width / 2;
        const left = Math.max(mg.l + 3, Math.min(x, mg.l + pw - width - 3));
        const right = left + width;
        const below = position.startsWith('bottom') ? py + gap + 14 < mg.t + ph : py - gap - 14 < mg.t;
        const y = py + (below ? 1 : -1) * (gap + 6);
        if (placed.some(p => Math.abs(p.y - y) < 15 && left < p.right + 6 && right > p.left - 6)) continue;
        placed.push({ left, right, y });
        const maxWidth = Math.max(1, pw - 6);
        ctx.strokeStyle = THEME.bg;
        ctx.lineWidth = 3;
        ctx.strokeText(label, left, y, maxWidth);
        ctx.fillText(label, left, y, maxWidth);
      }
    }
  }

  // ── Shapes (reference lines) ─────────────────────────────────────
  if (layout?.shapes) {
    for (const sh of layout.shapes) {
      if (sh.type === 'line') {
        const sx0 = sh.xref === 'paper' ? mg.l + (sh.x0 as number) * pw : mapX(sh.x0 as number);
        const sx1 = sh.xref === 'paper' ? mg.l + (sh.x1 as number) * pw : mapX(sh.x1 as number);
        const sy0 = sh.yref === 'paper' ? mg.t + (1 - (sh.y0 as number)) * ph :
          (sh.y0 === 'min' ? mg.t + ph : sh.y0 === 'max' ? mg.t : mapY(sh.y0 as number));
        const sy1 = sh.yref === 'paper' ? mg.t + (1 - (sh.y1 as number)) * ph :
          (sh.y1 === 'min' ? mg.t + ph : sh.y1 === 'max' ? mg.t : mapY(sh.y1 as number));
        ctx.strokeStyle = sh.line?.color ? plotColor(THEME, sh.line.color) : THEME.axis;
        ctx.lineWidth = sh.line?.width || 1;
        setDash(ctx, sh.line?.dash);
        ctx.beginPath(); ctx.moveTo(sx0, sy0); ctx.lineTo(sx1, sy1); ctx.stroke();
        ctx.setLineDash([]);
      }
    }
  }

  ctx.restore();

  // ── Axes border ──────────────────────────────────────────────────
  ctx.strokeStyle = THEME.axis;
  ctx.lineWidth = 1;
  ctx.setLineDash([]);
  ctx.strokeRect(mg.l, mg.t, pw, ph);

  // ── Tick labels ──────────────────────────────────────────────────
  ctx.fillStyle = THEME.text;
  ctx.font = THEME.fontSmall;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  let labelEnd = -Infinity;
  for (const t of xTicks) {
    const px = mapX(t);
    if (px >= mg.l - 1 && px <= mg.l + pw + 1) {
      const label = layout?.xaxis?.tickvals && layout.xaxis.ticktext?.[layout.xaxis.tickvals.indexOf(t)];
      const text = String(label ?? categoryLabels[t] ?? (xLog ? fmtLogNum(t) : fmtNum(t)));
      const half = Math.min(ctx.measureText(text).width, pw) / 2;
      const center = Math.max(half + 3, Math.min(px, w - half - 3));
      if (center - half < labelEnd) continue;
      ctx.fillText(text, center, mg.t + ph + 5, pw);
      labelEnd = center + half + 6;
    }
  }
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  let lastY = -Infinity;
  for (const t of yTicks) {
    const py = mapY(t);
    if (Math.abs(lastY - py) < 15) continue;
    if (py >= mg.t - 1 && py <= mg.t + ph + 1) {
      lastY = py;
      const label = layout?.yaxis?.tickvals && layout.yaxis.ticktext?.[layout.yaxis.tickvals.indexOf(t)];
      ctx.fillText(String(label ?? (yLog ? fmtLogNum(t) : fmtNum(t))), mg.l - 6, py, mg.l - (layout?.yaxis?.title ? 25 : 8));
    }
  }

  // ── Axis titles ──────────────────────────────────────────────────
  ctx.fillStyle = THEME.text;
  ctx.font = THEME.font;
  const xTitle = extractText(layout?.xaxis?.title);
  const yTitle = extractText(layout?.yaxis?.title);
  if (xTitle) {
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    ctx.fillText(xTitle, mg.l + pw / 2, mg.t + ph + 23, pw);
  }
  if (yTitle) {
    ctx.save();
    ctx.translate(5, mg.t + ph / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    ctx.fillText(yTitle, 0, 0, ph);
    ctx.restore();
  }

  // ── Chart title ──────────────────────────────────────────────────
  const title = extractText(layout?.title);
  if (title) {
    ctx.fillStyle = THEME.textStrong;
    ctx.font = THEME.fontTitle;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'bottom';
    ctx.fillText(title, w / 2, mg.t - 7, w - 12);
  }


}

// ── React Component ────────────────────────────────────────────────────

// Build a text alternative for the canvas from the layout titles, falling
// back to a generic label.
function chartAriaLabel(layout?: ChartLayout): string {
  const parts = [
    extractText(layout?.title),
    extractText(layout?.xaxis?.title),
    extractText(layout?.yaxis?.title),
  ].filter(Boolean);
  return parts.length > 0 ? parts.join(', ') : 'Data visualization';
}

export function CanvasChart({ data, layout, style }: CanvasChartProps) {
  const isFullscreen = useSimulationFullscreen();
  const insideMain = useIsInsideMain();
  const { containerRef, canvasRef } = useCanvasPlot((ctx, width, height) => {
    draw(ctx, width, height, data, layout);
  });

  const theme = useCanvasTheme();
  const legend =
    layout?.showlegend === false
      ? []
      : data.flatMap((trace, index) => {
          if (!trace.name || trace.showlegend === false) return [];
          const color = traceColor(theme, trace, index);
          return [
            <span key={index} className="inline-flex items-center gap-1.5">
              <i
                aria-hidden="true"
                className="w-4 border-t-[3px]"
                style={{
                  borderColor: color,
                  borderStyle:
                    trace.line?.dash === 'dot'
                      ? 'dotted'
                      : trace.line?.dash?.includes('dash')
                        ? 'dashed'
                        : 'solid',
                }}
              />
              {trace.name}
            </span>,
          ];
        });

  return (
    <div className="chart-stack" data-fs-role={isFullscreen && !insideMain ? 'chart' : undefined}>
      <div
        className="plot"
        ref={containerRef}
        style={
          isFullscreen && insideMain === 'main'
            ? { width: '100%', height: '100%' }
            : isFullscreen && !insideMain
              ? undefined
              : { width: style?.width || '100%', height: style?.height || Number(layout?.height) || 320 }
        }
      >
        <canvas
          ref={canvasRef}
          role="img"
          aria-label={chartAriaLabel(layout)}
          className="block h-full w-full rounded-lg"
        />
      </div>
      {legend.length > 0 && <div className="chart-legend">{legend}</div>}
    </div>
  );
}
