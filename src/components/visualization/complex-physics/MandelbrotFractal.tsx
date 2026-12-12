'use client';

import React, { useRef, useState, useCallback, useEffect } from 'react';
import {
  SimulationPanel,
  SimulationCanvas,
  SimulationSettings,
  SimulationConfig,
  SimulationMain,
  SimulationResults,
  SimulationLabel,
  SimulationButton,
  Slider,
} from '@/components/ui/simulation-standard';
import { useCanvasTheme } from '@/lib/use-theme';
import { rgbChannels } from '@/lib/canvas-theme';
import type { SimulationComponentProps } from '@/shared/types/simulation';

// Paint in short batches so a pan or iteration change can cancel a costly view.
function EscapeTimePlot({ center, zoom, limit }: { center: [number, number]; zoom: number; limit: number }) {
  const theme = useCanvasTheme();
  const ref = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = ref.current;
    const context = canvas?.getContext('2d');
    if (!canvas || !context) return;
    let frame = 0;
    const low = rgbChannels(theme.bg);
    const high = rgbChannels(theme.colors.cyan);
    const draw = () => {
      cancelAnimationFrame(frame);
      const rect = canvas.getBoundingClientRect();
      if (!rect.width || !rect.height) return;
      const scale = Math.min(window.devicePixelRatio || 1, 2048 / rect.width, 1440 / rect.height);
      const width = Math.max(1, Math.round(rect.width * scale));
      const height = Math.max(1, Math.round(rect.height * scale));
      const preview = canvas!.width !== width || canvas!.height !== height;
      if (preview) {
        canvas!.width = width;
        canvas!.height = height;
      }
      const unit = 2 / (height * zoom);
      let row = 0;

      // Finish as many strips as the frame budget permits. Leave the last
      // complete image visible while the next view is being computed.
      const surface = document.createElement('canvas');
      surface.width = width;
      surface.height = height;
      const buffer = surface.getContext('2d');
      if (!buffer) return;
      function paint() {
        const start = performance.now();
        do {
          const rows = Math.min(12, height - row);
          const strip = context!.createImageData(width, rows);
          for (let dy = 0; dy < rows; dy++) {
            const ci = center[1] + (height / 2 - row - dy - 0.5) * unit;
            for (let x = 0; x < width; x++) {
              const cr = center[0] + (x + 0.5 - width / 2) * unit;
              // The main cardioid and period-two bulb are known interior points.
              const q = (cr - 0.25) ** 2 + ci * ci;
              let n = 0,
                real = 0,
                imag = 0;
              if (q * (q + cr - 0.25) <= (ci * ci) / 4 || (cr + 1) ** 2 + ci * ci <= 1 / 16) n = limit;
              while (n < limit && real * real + imag * imag <= 4) {
                const nextReal = real * real - imag * imag + cr;
                imag = 2 * real * imag + ci;
                real = nextReal;
                n++;
              }
              const escaped = real * real + imag * imag > 4;
              const smooth = n + 1 - Math.log2(Math.log2(Math.hypot(real, imag) || 2));
              const band = escaped ? (1 - Math.cos(4 * Math.log1p(Math.max(0, smooth)))) / 2 : 0;
              const offset = (dy * width + x) * 4;
              strip.data[offset] = low[0] + (high[0] - low[0]) * band ** 2;
              strip.data[offset + 1] = low[1] + (high[1] - low[1]) * band;
              strip.data[offset + 2] = low[2] + (high[2] - low[2]) * band;
              strip.data[offset + 3] = 255;
            }
          }
          buffer!.putImageData(strip, 0, row);
          row += rows;
        } while (row < height && performance.now() - start < 7);
        if (row < height) {
          if (preview) context!.drawImage(surface, 0, 0);
          frame = requestAnimationFrame(paint);
        } else context!.drawImage(surface, 0, 0);
      }
      paint();
    };
    const observer = new ResizeObserver(draw);
    observer.observe(canvas);
    return () => {
      observer.disconnect();
      cancelAnimationFrame(frame);
    };
  }, [center, zoom, limit, theme]);

  return (
    <SimulationCanvas
      ref={ref}
      className="block h-full w-full"
      aria-label="Mandelbrot escape times in the complex plane"
    />
  );
}

const DEFAULT_CENTER: [number, number] = [-0.5, 0.0];
const DEFAULT_ZOOM = 0.75;
const ZOOM_SPEED = 1.1;

// ---------------------------------------------------------------------------
// Exported component
// ---------------------------------------------------------------------------

export default function MandelbrotFractal({}: SimulationComponentProps) {
  const [maxIter, setMaxIter] = useState<number[]>([200]);
  const [displayCenter, setDisplayCenter] = useState<[number, number]>(DEFAULT_CENTER);
  const [displayZoom, setDisplayZoom] = useState<number>(DEFAULT_ZOOM);

  const centerRef = useRef<[number, number]>([...DEFAULT_CENTER]);
  const zoomRef = useRef<number>(DEFAULT_ZOOM);

  const isDragging = useRef(false);
  const lastPointer = useRef<[number, number]>([0, 0]);
  const containerRef = useRef<HTMLDivElement>(null);
  const pointersRef = useRef<Map<number, { x: number; y: number }>>(new Map());
  const pinchStartDistRef = useRef<number | null>(null);
  const pinchStartZoomRef = useRef<number>(DEFAULT_ZOOM);

  const syncDisplay = useCallback(() => {
    setDisplayCenter([centerRef.current[0], centerRef.current[1]]);
    setDisplayZoom(zoomRef.current);
  }, []);

  const handlePointerDown = useCallback((e: React.PointerEvent<HTMLDivElement>) => {
    pointersRef.current.set(e.pointerId, { x: e.clientX, y: e.clientY });
    (e.currentTarget as HTMLDivElement).setPointerCapture(e.pointerId);

    if (pointersRef.current.size === 1) {
      isDragging.current = true;
      lastPointer.current = [e.clientX, e.clientY];
    } else if (pointersRef.current.size === 2) {
      // Start pinch
      isDragging.current = false;
      const pts = Array.from(pointersRef.current.values());
      pinchStartDistRef.current = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
      pinchStartZoomRef.current = zoomRef.current;
    }
  }, []);

  const handlePointerMove = useCallback(
    (e: React.PointerEvent<HTMLDivElement>) => {
      if (!pointersRef.current.has(e.pointerId)) return;
      pointersRef.current.set(e.pointerId, { x: e.clientX, y: e.clientY });

      if (pointersRef.current.size === 2 && pinchStartDistRef.current !== null && containerRef.current) {
        // Pinch zoom
        const rect = containerRef.current.getBoundingClientRect();
        const aspect = rect.width / rect.height;
        const pts = Array.from(pointersRef.current.values());
        const dist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
        const scale = dist / pinchStartDistRef.current;
        const newZoom = Math.max(0.3, Math.min(16384, pinchStartZoomRef.current * scale));

        // Center of pinch in normalized coords
        const midX = (((pts[0].x + pts[1].x) / 2 - rect.left) / rect.width) * 2.0 - 1.0;
        const midY = -((((pts[0].y + pts[1].y) / 2 - rect.top) / rect.height) * 2.0 - 1.0);

        const beforeX = centerRef.current[0] + (midX * aspect) / zoomRef.current;
        const beforeY = centerRef.current[1] + midY / zoomRef.current;

        zoomRef.current = newZoom;

        const afterX = centerRef.current[0] + (midX * aspect) / zoomRef.current;
        const afterY = centerRef.current[1] + midY / zoomRef.current;

        centerRef.current = [centerRef.current[0] + (beforeX - afterX), centerRef.current[1] + (beforeY - afterY)];

        syncDisplay();
        return;
      }

      if (!isDragging.current || !containerRef.current || pointersRef.current.size !== 1) return;
      const rect = containerRef.current.getBoundingClientRect();
      const dx = e.clientX - lastPointer.current[0];
      const dy = e.clientY - lastPointer.current[1];
      lastPointer.current = [e.clientX, e.clientY];

      const aspect = rect.width / rect.height;
      const scale = 2.0 / zoomRef.current;
      centerRef.current = [
        centerRef.current[0] - (dx / rect.width) * scale * aspect,
        centerRef.current[1] + (dy / rect.height) * scale,
      ];
      syncDisplay();
    },
    [syncDisplay]
  );

  const handlePointerUp = useCallback((e: React.PointerEvent<HTMLDivElement>) => {
    pointersRef.current.delete(e.pointerId);
    if (pointersRef.current.size < 2) {
      pinchStartDistRef.current = null;
    }
    if (pointersRef.current.size === 0) {
      isDragging.current = false;
    }
  }, []);

  const handlePointerLeave = useCallback((e: React.PointerEvent<HTMLDivElement>) => {
    pointersRef.current.delete(e.pointerId);
    if (pointersRef.current.size < 2) {
      pinchStartDistRef.current = null;
    }
    if (pointersRef.current.size === 0) {
      isDragging.current = false;
    }
  }, []);

  const handleWheel = useCallback(
    (e: WheelEvent) => {
      e.preventDefault();
      if (!containerRef.current) return;

      const rect = containerRef.current.getBoundingClientRect();
      const aspect = rect.width / rect.height;

      const mx = ((e.clientX - rect.left) / rect.width) * 2.0 - 1.0;
      const my = -(((e.clientY - rect.top) / rect.height) * 2.0 - 1.0);

      const beforeX = centerRef.current[0] + (mx * aspect) / zoomRef.current;
      const beforeY = centerRef.current[1] + my / zoomRef.current;

      const factor = e.deltaY < 0 ? ZOOM_SPEED : 1.0 / ZOOM_SPEED;
      zoomRef.current = Math.max(0.3, Math.min(16384, zoomRef.current * factor));

      const afterX = centerRef.current[0] + (mx * aspect) / zoomRef.current;
      const afterY = centerRef.current[1] + my / zoomRef.current;

      centerRef.current = [centerRef.current[0] + (beforeX - afterX), centerRef.current[1] + (beforeY - afterY)];

      syncDisplay();
    },
    [syncDisplay]
  );

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    el.addEventListener('wheel', handleWheel, { passive: false });
    return () => el.removeEventListener('wheel', handleWheel);
  }, [handleWheel]);

  const handleReset = useCallback(() => {
    centerRef.current = [...DEFAULT_CENTER];
    zoomRef.current = DEFAULT_ZOOM;
    syncDisplay();
  }, [syncDisplay]);

  const fmt = (n: number) => {
    if (Math.abs(n) < 0.001 && n !== 0) return n.toExponential(4);
    return n.toFixed(6);
  };

  return (
    <SimulationPanel title="Mandelbrot Explorer">

      {/* Controls */}
      <SimulationSettings>
        <SimulationButton variant="secondary" onClick={handleReset}>
          Whole set
        </SimulationButton>
        <SimulationButton
          onClick={() => {
            centerRef.current = [-0.745, 0.11];
            zoomRef.current = 40;
            syncDisplay();
          }}
        >
          Boundary detail
        </SimulationButton>
      </SimulationSettings>
      <SimulationConfig>
        <div>
          <SimulationLabel>Max Iterations: {maxIter[0]}</SimulationLabel>
          <Slider
            aria-label="Iteration limit"
            value={maxIter}
            onValueChange={setMaxIter}
            min={100}
            max={1000}
            step={10}
          />
        </div>
      </SimulationConfig>
      {/* Canvas container */}
      <SimulationMain
        className="relative overflow-hidden"
        style={{ height: 'clamp(240px, 42vw, 460px)', cursor: 'grab' }}
        scaleMode="fill"
      >
        <div
          ref={containerRef}
          className="w-full h-full"
          style={{ touchAction: 'none' }}
          tabIndex={0}
          role="group"
          aria-label="Mandelbrot view. Pan with arrow keys. Zoom with plus and minus."
          onKeyDown={(event) => {
            if (event.ctrlKey || event.metaKey || event.altKey) return;
            const step = 0.2 / zoomRef.current;
            switch (event.key) {
              case 'ArrowUp':
                centerRef.current[1] += step;
                break;
              case 'ArrowDown':
                centerRef.current[1] -= step;
                break;
              case 'ArrowLeft':
                centerRef.current[0] -= step;
                break;
              case 'ArrowRight':
                centerRef.current[0] += step;
                break;
              case '+':
              case '=':
                zoomRef.current = Math.min(16384, zoomRef.current * 1.5);
                break;
              case '-':
                zoomRef.current = Math.max(0.3, zoomRef.current / 1.5);
                break;
              default:
                return;
            }
            event.preventDefault();
            syncDisplay();
          }}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onPointerLeave={handlePointerLeave}
          onPointerCancel={handlePointerUp}
        >
          <EscapeTimePlot center={displayCenter} zoom={displayZoom} limit={maxIter[0]} />
        </div>
      </SimulationMain>
      <SimulationResults>
        <div className="flex flex-wrap items-center gap-4">
          <div className="text-sm text-[var(--text-soft)] font-mono space-y-1">
            <div>
              Center: ({fmt(displayCenter[0])}, {fmt(displayCenter[1])}i)
            </div>
            <div>Zoom: {displayZoom.toFixed(2)}x</div>
          </div>
        </div>

        <p className="text-xs text-[var(--text-soft)]">
          Drag or use arrow keys to pan. Pinch, scroll or press + and − to zoom.
        </p>
      </SimulationResults>
    </SimulationPanel>
  );
}
