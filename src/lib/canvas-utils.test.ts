import { afterEach, describe, expect, it, vi } from "vitest";
import { linearTicks, setupCanvasDpi } from "./canvas-utils";

afterEach(() => vi.unstubAllGlobals());

describe("canvas resolution", () => {
  it("uses logical coordinates without accumulating scale on redraw", () => {
    vi.stubGlobal("window", { devicePixelRatio: 3 });
    const ctx = { setTransform: vi.fn(), clearRect: vi.fn() };
    const canvas = { width: 0, height: 0, getContext: () => ctx } as unknown as HTMLCanvasElement;
    setupCanvasDpi(canvas, 320, 220);
    setupCanvasDpi(canvas, 320, 220);
    expect([canvas.width, canvas.height]).toEqual([640, 440]);
    expect(ctx.setTransform).toHaveBeenLastCalledWith(2, 0, 0, 2, 0, 0);
    expect(ctx.clearRect).toHaveBeenLastCalledWith(0, 0, 320, 220);

    window.devicePixelRatio = 1;
    setupCanvasDpi(canvas, 360, 240);
    expect([canvas.width, canvas.height]).toEqual([360, 240]);
    expect(ctx.setTransform).toHaveBeenLastCalledWith(1, 0, 0, 1, 0, 0);
  });
});

describe('linear chart labels', () => {
  it('keeps reference marks on the mobile weighted mean axis', () => {
    expect(linearTicks(9, 11.5, 3)).toEqual([9, 10, 11]);
    expect(linearTicks(9, 11.5, 4)).toEqual([9, 10, 11]);
  });

  it('includes exact decimal boundaries and handles a reversed or constant range', () => {
    expect(linearTicks(0.3, -0.3, 7)).toEqual([-0.3, -0.2, -0.1, 0, 0.1, 0.2, 0.3]);
    expect(linearTicks(2, 2)).toEqual([2]);
  });
});
