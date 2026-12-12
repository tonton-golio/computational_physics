"use client";

import { useState, useMemo, useRef, useEffect } from 'react';
import {
  SimulationPanel,
  SimulationCanvas,
  SimulationComparison,
  SimulationConfig,
  SimulationMain,
  SimulationAux,
  SimulationNote,
  SimulationLegend,
  SimulationLabel,
  Slider,
  CanvasChart,
  swatch,
  tint,
  type ChartTrace,
} from '@/components/ui/simulation-standard';
import { useCanvasTheme } from '@/lib/use-theme';
import type { SimulationComponentProps } from '@/shared/types/simulation';

const GRID = 21, CELL = 16;

function rfSize(layers: number, kernel: number) { return 1 + layers * (kernel - 1); }

export default function ReceptiveFieldGrowth({}: SimulationComponentProps) {
  const [numLayers, setNumLayers] = useState(3);
  const [kernelSize, setKernelSize] = useState(3);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const containerRef = useRef<HTMLDivElement>(null);

  const rf = useMemo(() => rfSize(numLayers, kernelSize), [numLayers, kernelSize]);

  const chartData: ChartTrace[] = useMemo(() => {
    const layers = Array.from({ length: 10 }, (_, i) => i + 1);
    return [3, 5, 7].map(ks => ({
      x: layers, y: layers.map(l => rfSize(l, ks)),
      type: 'scatter' as const, mode: 'lines+markers' as const,
      marker: { size: 4 },
      line: { color: ks === 3 ? swatch.blue : ks === 5 ? swatch.green : swatch.amber,
        width: ks === kernelSize ? 3 : 1.5, dash: (ks === kernelSize ? 'solid' : 'dash') as 'solid' | 'dash' },
      name: `${ks}x${ks} kernel`,
    }));
  }, [kernelSize]);

  const theme = useCanvasTheme();
  useEffect(() => {
    const canvas = canvasRef.current, container = containerRef.current;
    if (!canvas || !container) return;
    const redraw = () => {
      const total = GRID * CELL + 2, dpr = devicePixelRatio || 1;
      canvas.width = total * dpr; canvas.height = total * dpr;
      canvas.style.width = `${total}px`; canvas.style.height = `${total}px`;
      const ctx = canvas.getContext('2d'); if (!ctx) return;
      ctx.scale(dpr, dpr); ctx.clearRect(0, 0, total, total);
      const ctr = GRID >> 1, halfRF = rf >> 1;

      for (let r = 0; r < GRID; r++) for (let c = 0; c < GRID; c++) {
        const x = c * CELL + 1, y = r * CELL + 1;
        const dr = Math.abs(r - ctr), dc = Math.abs(c - ctr);
        if (r === ctr && c === ctr) ctx.fillStyle = theme.colors.red;
        else if (dr <= halfRF && dc <= halfRF) {
          const dist = Math.max(dr, dc) / (halfRF || 1);
          const layer = Math.ceil(Math.max(dr, dc) / Math.max(kernelSize - 1, 1));
          ctx.fillStyle = tint(theme.series[(layer + 2) % theme.series.length], Math.max(0.15, 1 - dist * 0.7));
        } else ctx.fillStyle = tint(theme.colors.gray, 0.15);
        ctx.fillRect(x, y, CELL - 1, CELL - 1);
        ctx.strokeStyle = tint(theme.colors.gray, 0.3); ctx.lineWidth = 0.5;
        ctx.strokeRect(x, y, CELL - 1, CELL - 1);
      }

      // RF outline
      const rfPx = Math.min(rf, GRID);
      const s = (ctr - (rfPx >> 1)) * CELL + 1;
      ctx.strokeStyle = theme.colors.blue; ctx.lineWidth = 2;
      ctx.strokeRect(s, s, rfPx * CELL, rfPx * CELL);

      // Layer rings
      for (let l = 1; l <= numLayers; l++) {
        const lrf = Math.min(rfSize(l, kernelSize), GRID), lh = lrf >> 1;
        const lp = (ctr - lh) * CELL + 1;
        ctx.strokeStyle = tint(theme.series[(l + 2) % theme.series.length], 0.6); ctx.lineWidth = 1;
        ctx.setLineDash([4, 3]); ctx.strokeRect(lp, lp, lrf * CELL, lrf * CELL); ctx.setLineDash([]);
      }
    };
    redraw();
    const ro = new ResizeObserver(redraw); ro.observe(container);
    return () => ro.disconnect();
  }, [numLayers, kernelSize, rf, theme]);

  return (
    <SimulationPanel title="Receptive Field Growth">
      <SimulationConfig>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4 w-full">
          <div>
            <SimulationLabel>Conv layers: {numLayers}</SimulationLabel>
            <Slider min={1} max={8} step={1} value={[numLayers]} onValueChange={([v]) => setNumLayers(v)} />
          </div>
          <div>
            <SimulationLabel>Kernel: {kernelSize}x{kernelSize}</SimulationLabel>
            <Slider min={3} max={7} step={2} value={[kernelSize]} onValueChange={([v]) => setKernelSize(v)} />
          </div>
        </div>
      </SimulationConfig>
      <SimulationComparison>
        <SimulationMain scaleMode="contain" className="flex flex-col items-center">
          <p className="text-sm text-[var(--text-muted)] mb-2 font-semibold">
            Input grid — RF = {rf}x{rf}{rf > GRID ? ` (exceeds ${GRID}x${GRID} view)` : ''}
          </p>
          <div ref={containerRef}><SimulationCanvas aria-label="Receptive field around the selected neuron" ref={canvasRef} /></div>
          <SimulationLegend items={[{ color: swatch.red, label: 'Neuron' }, { color: swatch.blue, label: 'RF boundary' }]} />
        </SimulationMain>
        <SimulationAux>
          <CanvasChart data={chartData} layout={{ title: { text: 'RF size vs. depth' },
            xaxis: { title: { text: 'Number of layers' } }, yaxis: { title: { text: 'Receptive field (px)' } },
            margin: { t: 40, b: 50, l: 60, r: 20 } }} style={{ width: '100%', height: 370 }} />
        </SimulationAux>
      </SimulationComparison>
      <SimulationNote>
        Each {kernelSize}x{kernelSize} conv layer expands the receptive field by {kernelSize - 1} pixels per
        direction. After {numLayers} layer{numLayers > 1 ? 's' : ''}, one neuron sees a {rf}x{rf} input
        region. Dashed rings show the cumulative RF at each depth.
      </SimulationNote>
    </SimulationPanel>
  );
}
