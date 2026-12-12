import { describe, expect, it } from 'vitest';
import {
  DARK_THEME,
  LIGHT_THEME,
  plotColor,
  rgbChannels,
  signedScale,
  simulationVariables,
  swatch,
  tint,
} from './canvas-theme';

function luminance(color: string) {
  const [r, g, b] = rgbChannels(color).map((channel) => {
    const v = channel / 255;
    return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4;
  });
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

describe.each([
  ['light', LIGHT_THEME],
  ['dark', DARK_THEME],
] as const)('%s plotting palette', (_, theme) => {
  it('resolves the same inks for HTML, SVG, translucent traces and canvas', () => {
    for (const [name, token] of Object.entries(swatch)) {
      const ink = theme.colors[name as keyof typeof theme.colors];
      expect(simulationVariables[`--sim-${name}`]).toContain(ink);
      expect(plotColor(theme, token)).toBe(ink);
      expect(plotColor(theme, tint(token, 0.5))).not.toContain('var(');
      const a = luminance(ink),
        b = luminance(theme.bg);
      expect((Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05), name).toBeGreaterThanOrEqual(4.5);
    }
  });

  it('keeps negative, zero and positive Wigner values consistent with the legend', () => {
    expect(signedScale(theme)).toEqual([
      [0, plotColor(theme, swatch.red)],
      [0.5, theme.bg],
      [1, plotColor(theme, swatch.blue)],
    ]);
  });
});
