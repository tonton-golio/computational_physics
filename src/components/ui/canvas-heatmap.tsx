"use client";

import React from 'react';
import { getCanvasTheme, plotColor } from '@/lib/canvas-theme';
import { extractText } from '@/lib/canvas-utils';
import { useSimulationFullscreen } from '@/lib/simulation-fullscreen-context';
import { useIsInsideMain } from '@/components/ui/simulation-main';
import { useCanvasPlot } from '@/lib/use-canvas-plot';

// ── Colorscales ────────────────────────────────────────────────────────

type ColorStop = [number, [number, number, number]];

const COLORSCALES: Record<string, ColorStop[]> = {
  Flare: [
    [0, [0, 0, 0]], [0.25, [117, 30, 12]], [0.5, [255, 59, 0]],
    [0.75, [255, 138, 0]], [1, [244, 241, 234]],
  ],
  RdBu: [
    [0, [103, 0, 31]], [0.25, [214, 96, 77]], [0.5, [247, 247, 247]],
    [0.75, [67, 147, 195]], [1, [5, 48, 97]],
  ],
  Greys: [
    [0, [0, 0, 0]], [1, [255, 255, 255]],
  ],
  Portland: [
    [0, [12, 51, 131]], [0.25, [10, 136, 186]], [0.5, [242, 211, 56]],
    [0.75, [242, 143, 56]], [1, [217, 30, 30]],
  ],
  Plasma: [
    [0, [13, 8, 135]], [0.25, [126, 3, 168]], [0.5, [204, 71, 120]],
    [0.75, [248, 149, 64]], [1, [240, 249, 33]],
  ],
};

function interpolateColor(stops: ColorStop[], t: number): [number, number, number] {
  const clamped = Math.max(0, Math.min(1, t));
  let lo = stops[0];
  let hi = stops[stops.length - 1];
  for (let i = 0; i < stops.length - 1; i++) {
    if (clamped >= stops[i][0] && clamped <= stops[i + 1][0]) {
      lo = stops[i];
      hi = stops[i + 1];
      break;
    }
  }
  const range = hi[0] - lo[0] || 1;
  const f = (clamped - lo[0]) / range;
  return [
    Math.round(lo[1][0] + (hi[1][0] - lo[1][0]) * f),
    Math.round(lo[1][1] + (hi[1][1] - lo[1][1]) * f),
    Math.round(lo[1][2] + (hi[1][2] - lo[1][2]) * f),
  ];
}

function parseColorscale(
  cs?: string | Array<[number, string]>,
): ColorStop[] {
  if (!cs || cs === 'Viridis' || cs === 'Hot' || cs === 'Inferno') return COLORSCALES.Flare;
  if (typeof cs === 'string') return COLORSCALES[cs] || COLORSCALES.Flare;
  // Custom array format: [[0, 'rgb(r,g,b)'], [1, 'rgb(r,g,b)']]
  return cs.map(([t, color]) => {
    if (/^#[0-9a-f]{6}$/i.test(color)) {
      const rgb = parseInt(color.slice(1), 16);
      return [t, [rgb >> 16, (rgb >> 8) & 255, rgb & 255]] as ColorStop;
    }
    const m = color.match(/(\d+)/g);
    if (m && m.length >= 3) return [t, [+m[0], +m[1], +m[2]]] as ColorStop;
    return [t, [128, 128, 128]] as ColorStop;
  });
}

// ── Types ──────────────────────────────────────────────────────────────

interface AxisTitle {
  text: string;
  font?: { size?: number; color?: string };
}

export interface HeatmapData {
  z: number[][];
  x?: (number | string)[];
  y?: (number | string)[];
  type?: 'heatmap' | 'contour' | 'histogram2d';
  colorscale?: string | Array<[number, string]>;
  showscale?: boolean;
  zmin?: number;
  zmax?: number;
  reversescale?: boolean;
  colorbar?: Record<string, unknown>;
  name?: string;
}

interface AnnotationConfig {
  x: number | string;
  y: number | string;
  text: string;
  showarrow?: boolean;
  font?: { size?: number; color?: string };
  xref?: string;
  yref?: string;
}

export interface HeatmapLayout {
  title?: string | { text: string; font?: { size?: number } };
  xaxis?: { title?: string | AxisTitle; [key: string]: unknown };
  yaxis?: { title?: string | AxisTitle; [key: string]: unknown };
  margin?: { t?: number; r?: number; b?: number; l?: number };
  annotations?: AnnotationConfig[];
  /** A square neighborhood in zero-based input matrix coordinates. */
  selection?: { row: number; col: number; radius: number };
  /** Paths in the coordinates of the uniformly spaced heatmap samples. */
  paths?: { x: number[]; y: number[]; color: string; dashed?: boolean }[];
  [key: string]: unknown;
}

export interface CanvasHeatmapProps {
  data: (HeatmapData | { [key: string]: unknown })[];
  layout?: HeatmapLayout;
  style?: React.CSSProperties;
  ariaLabel?: string;
}

// ── Utility ────────────────────────────────────────────────────────────

function fmtNum(v: number): string {
  if (v === 0) return '0';
  const abs = Math.abs(v);
  if (abs >= 1000) return v.toFixed(0);
  if (abs >= 1) return v.toFixed(1);
  return v.toPrecision(2);
}

// ── Draw ───────────────────────────────────────────────────────────────

function draw(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  data: CanvasHeatmapProps['data'],
  layout?: HeatmapLayout,
) {
  const THEME = getCanvasTheme();
  const mg = {
    t: layout?.margin?.t ?? 40,
    r: layout?.margin?.r ?? 50,
    b: layout?.margin?.b ?? 50,
    l: layout?.margin?.l ?? 60,
  };
  const showScale = (data[0] as HeatmapData)?.showscale !== false;

  if (extractText(layout?.title)) mg.t = Math.max(30, mg.t);
  if (layout?.xaxis?.title) mg.b = Math.max(44, mg.b);
  if (layout?.yaxis?.title) mg.l = Math.max(54, mg.l);
  if (showScale) mg.r = Math.max(62, mg.r);
  let pw = w - mg.l - mg.r;
  let ph = h - mg.t - mg.b;
  const square = layout?.yaxis?.scaleanchor === 'x';
  if (square) {
    const size = Math.min(pw, ph);
    mg.l += (pw - size) / 2;
    mg.t += (ph - size) / 2;
    pw = ph = size;
  }
  if (pw <= 0 || ph <= 0) return;

  // Clear
  ctx.fillStyle = THEME.bg;
  ctx.fillRect(0, 0, w, h);

  // Get first heatmap data
  const hm = data[0] as HeatmapData;
  if (!hm?.z || hm.z.length === 0) return;

  const rows = hm.z.length;
  const cols = hm.z[0]?.length ?? 0;
  if (cols === 0) return;

  // Value range
  let zMin = hm.zmin ?? Infinity;
  let zMax = hm.zmax ?? -Infinity;
  if (!isFinite(zMin) || !isFinite(zMax)) {
    for (const row of hm.z) {
      for (const v of row) {
        if (isFinite(v)) {
          if (hm.zmin == null && v < zMin) zMin = v;
          if (hm.zmax == null && v > zMax) zMax = v;
        }
      }
    }
  }
  const zRange = zMax - zMin || 1;

  const stops = parseColorscale(hm.colorscale);

  // Numeric axes increase upward. Matrix rows keep their supplied order.
  const ascending = layout?.yaxis?.autorange !== 'reversed' && typeof hm.y?.[0] === 'number' && Number(hm.y.at(-1)) > hm.y[0];
  const rowAt = (r: number) => ascending ? rows - 1 - r : r;
  const label = (v: string | number) => typeof v === 'number' ? String(+v.toPrecision(3)) : v;
  // Draw cells
  const cellW = pw / cols;
  const cellH = ph / rows;

  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const v = hm.z[r][c];
      let t = (v - zMin) / zRange;
      if (hm.reversescale) t = 1 - t;
      const [cr, cg, cb] = interpolateColor(stops, t);
      ctx.fillStyle = `rgb(${cr},${cg},${cb})`;
      ctx.fillRect(mg.l + c * cellW, mg.t + rowAt(r) * cellH, cellW + 0.5, cellH + 0.5);
    }
  }

  if (layout?.selection) {
    const { row, col, radius } = layout.selection;
    const left = Math.max(0, col - radius);
    const top = Math.max(0, rowAt(row) - radius);
    const right = Math.min(cols, col + radius + 1);
    const bottom = Math.min(rows, rowAt(row) + radius + 1);
    const box = [
      mg.l + left * cellW + 2, mg.t + top * cellH + 2,
      (right - left) * cellW - 4, (bottom - top) * cellH - 4,
    ] as const;
    ctx.save();
    ctx.strokeStyle = '#000';
    ctx.lineWidth = 4;
    ctx.strokeRect(...box);
    ctx.strokeStyle = '#ff8a00';
    ctx.lineWidth = 2;
    ctx.strokeRect(...box);
    ctx.restore();
  }

  if (layout?.paths) {
    // Map to cell centers so resizing and colorbar changes cannot move the path.
    const index = (v: number, axis: HeatmapData['x']) => {
      if (!axis || axis.length < 2) return v;
      return (v - Number(axis[0])) * (axis.length - 1) / (Number(axis.at(-1)) - Number(axis[0]));
    };
    ctx.save();
    ctx.beginPath();
    ctx.rect(mg.l, mg.t, pw, ph);
    ctx.clip();
    for (const path of layout.paths) {
      const px = (i: number) => mg.l + (index(path.x[i], hm.x) + 0.5) * cellW;
      const py = (i: number) => mg.t + (rowAt(index(path.y[i], hm.y)) + 0.5) * cellH;
      ctx.beginPath();
      path.x.forEach((_, i) => ctx.lineTo(px(i), py(i)));
      const ink = plotColor(THEME, path.color);
      ctx.strokeStyle = THEME.bg;
      ctx.lineWidth = 5;
      ctx.stroke();
      ctx.strokeStyle = ink;
      ctx.lineWidth = 2.5;
      ctx.setLineDash(path.dashed ? [5, 4] : []);
      ctx.stroke();
      ctx.setLineDash([]);
      if (path.x.length) {
        ctx.fillStyle = ink;
        for (const i of [0, path.x.length - 1]) {
          ctx.beginPath();
          ctx.arc(px(i), py(i), i ? 4 : 5, 0, Math.PI * 2);
          ctx.fill();
          ctx.strokeStyle = THEME.bg;
          ctx.lineWidth = 1.5;
          ctx.stroke();
        }
      }
    }
    ctx.restore();
  }

  // Annotations (cell values)
  if (layout?.annotations) {
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.font = THEME.fontAnnotation;
    for (const ann of layout.annotations) {
      const col = typeof ann.x === 'number' ? ann.x : hm.x?.indexOf(ann.x) ?? -1;
      const row = typeof ann.y === 'number' ? ann.y : hm.y?.indexOf(ann.y) ?? -1;
      if (row < 0 || col < 0 || row >= rows || col >= cols) continue;
      const px = mg.l + (col + 0.5) * cellW;
      const py = mg.t + (rowAt(row) + 0.5) * cellH;
      const fraction = (hm.z[row][col] - zMin) / zRange;
      const [r, g, b] = interpolateColor(stops, hm.reversescale ? 1 - fraction : fraction);
      ctx.fillStyle = (0.299 * r + 0.587 * g + 0.114 * b) > 135 ? '#000' : '#fff';
      if (ann.font?.size) {
        ctx.font = THEME.fontTitle;
        ctx.fillText(String(ann.text), px, py);
      } else if (cellW > 12 && cellH > 11) {
        ctx.fillText(String(ann.text), px, py, cellW - 2);
      }
    }
  }

  // X labels
  if (hm.x && layout?.xaxis?.showticklabels !== false) {
    ctx.fillStyle = THEME.text;
    ctx.font = THEME.fontSmall;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    const step = Math.max(1, Math.ceil(44 / cellW));
    for (let c = 0; c < cols; c += step) {
      const x = mg.l + (c + 0.5) * cellW;
      const available = Math.min(step * cellW - 3, 2 * x, 2 * (w - x));
      ctx.fillText(label(hm.x[c] ?? c), x, mg.t + ph + 4, available);
    }
  }

  // Y labels
  if (hm.y && layout?.yaxis?.showticklabels !== false) {
    ctx.fillStyle = THEME.text;
    ctx.font = THEME.fontSmall;
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    const step = Math.max(1, Math.ceil(26 / cellH));
    for (let r = 0; r < rows; r += step) {
      ctx.fillText(label(hm.y[r] ?? r), mg.l - 6, mg.t + (rowAt(r) + 0.5) * cellH, 32);
    }
  }

  // Colorbar
  if (showScale) {
    const cbX = mg.l + pw + 10;
    const cbW = 10;
    const cbH = ph;
    const labelWidth = w - cbX - cbW - 6;
    for (let py = 0; py < cbH; py++) {
      const t = 1 - py / cbH;
      const [cr, cg, cb] = interpolateColor(stops, hm.reversescale ? 1 - t : t);
      ctx.fillStyle = `rgb(${cr},${cg},${cb})`;
      ctx.fillRect(cbX, mg.t + py, cbW, 2);
    }
    ctx.strokeStyle = THEME.axis;
    ctx.lineWidth = 1;
    ctx.strokeRect(cbX, mg.t, cbW, cbH);
    // Colorbar labels
    ctx.fillStyle = THEME.text;
    ctx.font = THEME.fontSmall;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.fillText(fmtNum(zMax), cbX + cbW + 3, mg.t, labelWidth);
    ctx.textBaseline = 'bottom';
    ctx.fillText(fmtNum(zMin), cbX + cbW + 3, mg.t + cbH, labelWidth);
    ctx.textBaseline = 'middle';
    ctx.fillText(fmtNum((zMin + zMax) / 2), cbX + cbW + 3, mg.t + cbH / 2, labelWidth);
  }

  // Border
  ctx.strokeStyle = THEME.axis;
  ctx.lineWidth = 1;
  ctx.strokeRect(mg.l, mg.t, pw, ph);

  // Axis titles
  const xTitle = extractText(layout?.xaxis?.title as string | { text: string });
  const yTitle = extractText(layout?.yaxis?.title as string | { text: string });
  ctx.fillStyle = THEME.text;
  ctx.font = THEME.font;
  if (xTitle) {
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    ctx.fillText(xTitle, mg.l + pw / 2, mg.t + ph + 23, pw);
  }
  if (yTitle) {
    ctx.save();
    ctx.translate(Math.max(3, mg.l - 53), mg.t + ph / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    ctx.fillText(yTitle, 0, 0, ph);
    ctx.restore();
  }

  // Title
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
function heatmapAriaLabel(layout?: HeatmapLayout): string {
  const parts = [
    extractText(layout?.title),
    extractText(layout?.xaxis?.title as string | { text: string }),
    extractText(layout?.yaxis?.title as string | { text: string }),
  ].filter(Boolean);
  return parts.length > 0 ? parts.join(', ') : 'Data visualization';
}

export function CanvasHeatmap({ data, layout, style, ariaLabel }: CanvasHeatmapProps) {
  const isFullscreen = useSimulationFullscreen();
  const insideMain = useIsInsideMain();
  const { containerRef, canvasRef } = useCanvasPlot((ctx, width, height) => {

    draw(ctx, width, height, data, layout);
  });

  return (
    <div
      className={layout?.yaxis?.scaleanchor === 'x' ? "plot square-plot" : "plot"}
      ref={containerRef}
      data-fs-role={isFullscreen && !insideMain ? 'chart' : undefined}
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
        aria-label={ariaLabel || heatmapAriaLabel(layout)}
        className="block h-full w-full rounded-lg"
      />
    </div>
  );
}
