'use client';

import { useLayoutEffect, useRef } from 'react';
import { setupCanvasDpi } from './canvas-utils';
import { useCanvasTheme } from './use-theme';

type Paint = (ctx: CanvasRenderingContext2D, width: number, height: number) => void;

export function useCanvasPlot(paint: Paint) {
  const containerRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const redraw = useRef<() => void>(() => {});
  const theme = useCanvasTheme();

  // Draw on data changes even if the container stays the same size.
  useLayoutEffect(() => {
    const container = containerRef.current;
    const canvas = canvasRef.current;
    if (!container || !canvas) return;

    let lastSize = '';
    redraw.current = () => {
      const width = container.clientWidth;
      const height = container.clientHeight;
      const size = `${width}:${height}:${window.devicePixelRatio}`;
      if (!width || !height || size === lastSize) return;
      const ctx = setupCanvasDpi(canvas, width, height);
      if (!ctx) return;
      lastSize = size;
      ctx.save();
      try {
        paint(ctx, width, height);
      } finally {
        ctx.restore();
      }
    };
    redraw.current();
  });

  // One observer per plot, including plots animated at frame rate.
  useLayoutEffect(() => {
    const container = containerRef.current;
    if (!container) return;
    const resize = () => redraw.current();
    const observer = new ResizeObserver(resize);
    observer.observe(container);
    window.addEventListener('resize', resize);
    return () => {
      observer.disconnect();
      window.removeEventListener('resize', resize);
    };
  }, []);

  return { containerRef, canvasRef, theme };
}
