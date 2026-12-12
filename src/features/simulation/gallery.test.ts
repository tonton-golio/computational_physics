import { describe, expect, it, vi } from "vitest";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { resolveSimulationDefinition, simulationGroups } from "./simulation-manifest";

import type { SimulationComponent } from "@/shared/types/simulation";

// Resolve client-only Next chunks in Node so the same check covers every registry.
type Lazy = { loadComponent: () => Promise<{ default: SimulationComponent }> };
vi.mock("next/dynamic", () => ({ default: (loadComponent: Lazy["loadComponent"]) => ({ loadComponent }) }));

// Exercise the shared plot geometry at phone and desktop widths without a DOM.
// This validates drawing coordinates. It does not emulate rasterization or WebGL.
vi.mock("@/lib/use-canvas-plot", () => ({
  useCanvasPlot(paint: (ctx: CanvasRenderingContext2D, width: number, height: number) => void) {
    const ctx = new Proxy({} as CanvasRenderingContext2D, {
      get(_target, key) {
        if (key === "measureText") return (label: string) => ({ width: label.length * 7 });
        return (...args: unknown[]) => {
          if (args.some(arg => typeof arg === "number" && !Number.isFinite(arg))) {
            throw new Error(`Invalid coordinates for ${String(key)}(${args.join(", ")})`);
          }
        };
      },
    });
    paint(ctx, 264, 240);
    paint(ctx, 800, 420);
    return {};
  },
}));

describe("simulation gallery", () => {
  for (const { title, ids, topic } of simulationGroups) {
    it(`renders the initial controls for ${title}`, async () => {
      for (const id of ids) {
        const definition = await resolveSimulationDefinition(id);
        expect(definition?.topic, id).toBe(topic);
        const entry = (await definition?.load()) as SimulationComponent | Lazy | null;
        if (!entry) throw new Error(`Missing component for ${id}`);
        const component = "loadComponent" in entry ? (await entry.loadComponent()).default : entry;
        let html: string;
        try {
          html = renderToStaticMarkup(createElement(component, { id }));
        } catch (error) {
          throw new Error(`Failed to render ${id}`, { cause: error });
        }
        expect(html, id).not.toContain("NaN");
        expect(html.length, id).toBeGreaterThan(0);
      }
    }, 20000);
  }
});
