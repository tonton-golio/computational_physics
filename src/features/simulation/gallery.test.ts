/// <reference types="vite/client" />
import { describe, expect, it, vi } from 'vitest';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import {
  resolveSimulationDefinition,
  simulationGroups,
  plates,
  plateNumber,
} from './simulation-manifest';

import { simulationTitle, SIMULATION_DESCRIPTIONS } from '@/lib/simulation-descriptions';
import { getCanvasTheme } from '@/lib/canvas-theme';
import type { SimulationComponent } from '@/shared/types/simulation';

// Resolve client-only Next chunks in Node so the same check covers every registry.
type Lazy = { loadComponent: () => Promise<{ default: SimulationComponent }> };
vi.mock('next/dynamic', () => ({
  default: (loadComponent: Lazy['loadComponent']) => ({ loadComponent }),
}));

// Match the hook and imperative canvas palette without a browser document.
const mode = vi.hoisted(() => ({ dark: true }));
vi.mock('@/lib/canvas-theme', async (importOriginal) => {
  const palette = await importOriginal<typeof import('@/lib/canvas-theme')>();
  return { ...palette, getCanvasTheme: (dark = mode.dark) => palette.getCanvasTheme(dark) };
});
vi.mock('@/lib/use-theme', () => ({
  useTheme: () => (mode.dark ? 'dark' : 'light'),
  useCanvasTheme: () => getCanvasTheme(),
}));

// Exercise the shared plot geometry at phone and desktop widths without a DOM.
// This validates drawing coordinates. It does not emulate rasterization or WebGL.
vi.mock('@/lib/use-canvas-plot', () => ({
  useCanvasPlot(paint: (ctx: CanvasRenderingContext2D, width: number, height: number) => void) {
    const ctx = new Proxy({} as CanvasRenderingContext2D, {
      set(target, key, value) {
        if (
          (key === 'fillStyle' || key === 'strokeStyle') &&
          /var\(|NaN|undefined/.test(String(value))
        ) {
          throw new Error(`Unresolved canvas ink ${value}`);
        }
        return Reflect.set(target, key, value);
      },
      get(_target, key) {
        if (key === 'measureText') return (label: string) => ({ width: label.length * 7 });
        return (...args: unknown[]) => {
          if (args.some((arg) => typeof arg === 'number' && !Number.isFinite(arg))) {
            throw new Error(`Invalid coordinates for ${String(key)}(${args.join(', ')})`);
          }
        };
      },
    });
    paint(ctx, 264, 240);
    paint(ctx, 800, 420);
    return { theme: getCanvasTheme() };
  },
}));

describe('simulation gallery', () => {
  it('covers every registered ID, including those without a lesson placeholder', async () => {
    const registries = import.meta.glob<Record<string, Record<string, SimulationComponent>>>(
      '../../components/visualization/*Simulations.tsx'
    );
    const ids: string[] = [];
    for (const load of Object.values(registries)) {
      for (const [name, registry] of Object.entries(await load())) {
        if (name.endsWith('_SIMULATIONS')) ids.push(...Object.keys(registry));
      }
    }
    expect(ids.sort()).toEqual(simulationGroups.flatMap((group) => group.ids).sort());
  }, 20000);

  it('numbers every distinct gallery entry once, including the LU alias', () => {
    const ids = simulationGroups.flatMap((group) => group.ids);
    expect(plates).toHaveLength(ids.length - 1);
    expect(new Set(ids.map(plateNumber)).size).toBe(plates.length);
    expect(ids.map(plateNumber)).not.toContain('000');
    expect(plateNumber('lu-decomposition')).toBe(plateNumber('lu-decomp-demo'));
  });

  for (const { title, ids, topic } of simulationGroups) {
    it.each(['light', 'dark'])(
      `renders ${title} with standard slots in %s mode`,
      async (theme) => {
        mode.dark = theme === 'dark';
        for (const id of ids) {
          expect(SIMULATION_DESCRIPTIONS[id], id).toBeTruthy();
          expect(simulationTitle(id), id).not.toEqual(SIMULATION_DESCRIPTIONS[id]);
          const definition = await resolveSimulationDefinition(id);
          expect(definition?.topic, id).toBe(topic);
          const entry = (await definition?.load()) as SimulationComponent | Lazy | null;
          if (!entry) throw new Error(`Missing component for ${id}`);
          const component =
            'loadComponent' in entry ? (await entry.loadComponent()).default : entry;
          let html: string;
          try {
            html = renderToStaticMarkup(createElement(component, { id }));
          } catch (error) {
            throw new Error(`Failed to render ${id}`, { cause: error });
          }
          expect(html, id).not.toContain('NaN');
          expect(html, id).toMatch(/^<div class="sim-panel"/);
          expect(html.match(/class="sim-panel"/g), id).toHaveLength(1);
          const slots = [...html.matchAll(/data-sim-slot="([^"]+)"/g)].map((match) => match[1]);
          expect(slots[0], id).toBe('title');
          expect(
            slots.filter((slot) => slot === 'main'),
            id
          ).toHaveLength(1);
          const main = slots.indexOf('main');
          expect(slots.slice(0, main), id).not.toContain('results');
          expect(slots.slice(0, main), id).not.toContain('aux');
          expect(slots.slice(0, main), id).not.toContain('note');
          expect(slots.slice(main), id).not.toContain('settings');
          expect(slots.slice(main), id).not.toContain('config');
          expect(html, id).not.toMatch(/coming soon|\\u[0-9a-f]{4}/i);
        }
      },
      20000
    );
  }
});
