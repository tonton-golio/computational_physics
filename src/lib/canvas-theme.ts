export interface CanvasTheme {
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

const FONT_STACK = 'system-ui, -apple-system, sans-serif';

export const DARK_THEME: CanvasTheme = {
  bg: '#172321',
  grid: '#34463e',
  axis: '#698076',
  text: '#c0d0c5',
  textStrong: '#edf3ea',
  legendBg: 'rgba(23,35,33,0.85)',
  font: `500 13px ${FONT_STACK}`,
  fontTitle: `600 14px ${FONT_STACK}`,
  fontSmall: `11px ${FONT_STACK}`,
  fontAnnotation: `11px ${FONT_STACK}`,
};

export const LIGHT_THEME: CanvasTheme = {
  bg: '#fffef9',
  grid: '#d9dfd4',
  axis: '#7b8d80',
  text: '#405750',
  textStrong: '#192e29',
  legendBg: 'rgba(255,254,249,0.9)',
  font: `500 13px ${FONT_STACK}`,
  fontTitle: `600 14px ${FONT_STACK}`,
  fontSmall: `11px ${FONT_STACK}`,
  fontAnnotation: `11px ${FONT_STACK}`,
};

export function getCanvasTheme(): CanvasTheme {
  if (typeof document === 'undefined') return DARK_THEME;
  return document.documentElement.getAttribute('data-theme') === 'light' ? LIGHT_THEME : DARK_THEME;
}
