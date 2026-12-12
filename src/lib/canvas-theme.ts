// Named inks are shared by HTML, SVG, chart traces, Canvas 2D and Three.js.
// Keep a trace's token unresolved until paint so a theme switch never needs
// to regenerate samples, restart a simulation or invalidate a data memo.
const LIGHT = {
  ink: '#181817',
  red: '#bf3317',
  amber: '#925500',
  blue: '#256691',
  purple: '#735591',
  green: '#24684f',
  pink: '#a14061',
  gray: '#64635e',
  cyan: '#006975',
  lime: '#516a19',
  orange: '#ac4905',
  indigo: '#464fa0',
};
const DARK: typeof LIGHT = {
  ink: '#f4f1ea',
  red: '#ff7954',
  amber: '#ffb348',
  blue: '#74bcd4',
  purple: '#ba9bdf',
  green: '#8cc59f',
  pink: '#e48baf',
  gray: '#aaa9a1',
  cyan: '#56d5c9',
  lime: '#b3cc70',
  orange: '#ff9856',
  indigo: '#a4abff',
};
type Color = keyof typeof LIGHT;
const names = Object.keys(LIGHT) as Color[];
export const swatch = Object.fromEntries(
  names.map((name) => [name, `var(--sim-${name})`])
) as Record<Color, string>;

// The document sets color-scheme along with data-theme. CSS selects the
// right values even before hydration, without a second copy of this palette.
export const simulationVariables = Object.fromEntries(
  names.map((name) => [`--sim-${name}`, `light-dark(${LIGHT[name]}, ${DARK[name]})`])
);

export const canvasFamily = 'ui-monospace, SFMono-Regular, Menlo, Consolas, monospace';
export const canvasFont = (size: number, weight = 400) => `${weight} ${size}px ${canvasFamily}`;
function makeTheme(colors: typeof LIGHT, bg: string, grid: string, axis: string, text: string) {
  return {
    colors,
    series: Object.values(colors),
    bg,
    grid,
    axis,
    text,
    textStrong: colors.ink,
    font: canvasFont(13, 500),
    fontTitle: canvasFont(14, 600),
    fontSmall: canvasFont(11),
    fontAnnotation: canvasFont(11),
  };
}
export type CanvasTheme = ReturnType<typeof makeTheme>;
export const DARK_THEME = makeTheme(DARK, '#181817', '#3b3b38', '#8f8f88', '#cfcdc6');
export const LIGHT_THEME = makeTheme(LIGHT, '#fcfaf5', '#dbd8cf', '#85837c', '#41413c');

export function getCanvasTheme(
  dark = typeof document === 'undefined' || document.documentElement.dataset.theme !== 'light'
): CanvasTheme {
  return dark ? DARK_THEME : LIGHT_THEME;
}

// Translucent traces/regions can be specified before the theme is known.
export function tint(color: string, opacity: number) {
  const alpha = Math.min(1, Math.max(0, opacity));
  if (/^#[0-9a-f]{6}$/i.test(color))
    return (
      color +
      Math.round(255 * alpha)
        .toString(16)
        .padStart(2, '0')
    );
  return `color-mix(in srgb, ${color} ${alpha * 100}%, transparent)`;
}

export function plotColor(theme: CanvasTheme, color: string | undefined, index = 0): string {
  if (!color) return theme.series[index % theme.series.length];
  if (!color.includes('var(')) return color;
  return color.replace(/var\(--sim-(\w+)\)/g, (_, name: Color) => theme.colors[name] ?? theme.text);
}

export function rgbChannels(hex: string): [number, number, number] {
  const value = Number.parseInt(hex.slice(1), 16);
  return [value >> 16, (value >> 8) & 255, value & 255];
}

export function mixInk(a: string, b: string, fraction: number) {
  const end = rgbChannels(b);
  const t = Math.min(1, Math.max(0, fraction));
  return (
    'rgb(' +
    rgbChannels(a)
      .map((v, i) => Math.round(v + (end[i] - v) * t))
      .join(',') +
    ')'
  );
}

// Keep zero neutral and preserve the sign convention across 2D and 3D.
export function signedScale(theme: CanvasTheme): [number, string][] {
  return [
    [0, theme.colors.red],
    [0.5, theme.bg],
    [1, theme.colors.blue],
  ];
}

// A cyclic quantity (heading or cluster identity) needs a continuous hue.
export function cyclicInk(theme: CanvasTheme, degrees: number) {
  return `hsl(${degrees} 65% ${theme === DARK_THEME ? 68 : 37}%)`;
}

export function spectrum({ colors }: CanvasTheme) {
  return [colors.blue, colors.cyan, colors.green, colors.amber, colors.red];
}

// Neutral lighting does not change the material's hue.
export const sceneLight = { white: '#ffffff', paper: '#f4f1ea' };

// Pixel channels can encode data directly (images and 3-vector embeddings).
export function dataPixel(r: number, g: number, b: number) {
  return `rgb(${r}, ${g}, ${b})`;
}

export function contrastingInk(r: number, g: number, b: number) {
  const linear = (channel: number) => {
    const v = channel / 255;
    return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4;
  };
  const luminance = 0.2126 * linear(r) + 0.7152 * linear(g) + 0.0722 * linear(b);
  return luminance > 0.179 ? '#000000' : '#ffffff';
}
