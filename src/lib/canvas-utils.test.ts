import { afterEach, describe, expect, it, vi } from "vitest";
import { setupCanvasDpi } from "./canvas-utils";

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
