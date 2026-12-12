export interface CanvasTheme {
  series: string[];
  bg: string;
  grid: string;
  axis: string;
  text: string;
  textStrong: string;
  legendBg: string;
  font: string;
  fontTitle: string;
  fontSmall: string;
  fontAnnotation: string;
}

const FONT_STACK = 'ui-monospace, Menlo, Consolas, monospace';

export const DARK_THEME: CanvasTheme = {
  series: ['#f4f1ea', '#ff5726', '#ffb348', '#74bcd4', '#ba9bdf', '#8cc59f', '#e48baf', '#99998f'],
  bg: '#181817',
  grid: '#3b3b38',
  axis: '#8f8f88',
  text: '#cfcdc6',
  textStrong: '#ffffff',
  legendBg: '#181817',
  font: `500 13px ${FONT_STACK}`,
  fontTitle: `600 14px ${FONT_STACK}`,
  fontSmall: `11px ${FONT_STACK}`,
  fontAnnotation: `11px ${FONT_STACK}`,
};

export const LIGHT_THEME: CanvasTheme = {
  series: ['#181817', '#dc3806', '#aa6500', '#256691', '#735591', '#2b705a', '#a14061', '#706f69'],
  bg: '#fcfaf5',
  grid: '#dbd8cf',
  axis: '#85837c',
  text: '#41413c',
  textStrong: '#171715',
  legendBg: '#fcfaf5',
  font: `500 13px ${FONT_STACK}`,
  fontTitle: `600 14px ${FONT_STACK}`,
  fontSmall: `11px ${FONT_STACK}`,
  fontAnnotation: `11px ${FONT_STACK}`,
};

export function getCanvasTheme(): CanvasTheme {
  if (typeof document === 'undefined') return DARK_THEME;
  return document.documentElement.getAttribute('data-theme') === 'light' ? LIGHT_THEME : DARK_THEME;
}

// Older traces specify literal swatches, including CSS variables which the
// Canvas 2D API cannot resolve. Use the same ink for a trace and its legend.
const seriesIndex: Record<string, number> = {
  'var(--accent)': 1, 'var(--accent-secondary, #e67e22)': 0, 'var(--text-muted)': 7,
  '#ffffff': 0, 'cyan': 3,
  '#3b82f6': 0, '#ef4444': 1, '#f87171': 1, '#f97316': 1,
  '#f59e0b': 2, '#fbbf24': 2, '#facc15': 2,
  '#60a5fa': 3, '#22d3ee': 3, '#06b6d4': 3,
  '#8b5cf6': 4, '#a855f7': 4,
  '#10b981': 5, '#22c55e': 5, '#4ade80': 5, '#34d399': 5,
  '#ec4899': 6, '#f472b6': 6,
  '#9ca3af': 7, '#6b7280': 7, '#94a3b8': 7, '#8fa3c4': 7,
};

export function plotColor(theme: CanvasTheme, color: string | undefined, index = 0): string {
  if (!color) return theme.series[index % theme.series.length];
  const slot = seriesIndex[color];
  return slot === undefined ? color : theme.series[slot];
}
