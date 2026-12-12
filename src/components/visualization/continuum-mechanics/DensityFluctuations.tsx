"use client";

import React, { useRef, useEffect, useCallback, useState } from 'react';
import {
  SimulationPanel,
  SimulationCanvas,
  SimulationMain,
  SimulationLegend,
  swatch,
} from '@/components/ui/simulation-standard';
import { useCanvasTheme } from '@/lib/use-theme';
import type { SimulationComponentProps } from '@/shared/types/simulation';

/**
 * Visualises the continuum approximation by showing the same field of
 * randomly-placed particles at three zoom levels.  At the smallest scale
 * density fluctuates wildly; at a macroscopic scale it smooths out,
 * justifying the continuum assumption.
 */

const PARTICLE_COUNT = 600;
function seededRandom(seed: number) {
  let s = seed;
  return () => {
    s = (s * 16807 + 0) % 2147483647;
    return s / 2147483647;
  };
}

interface PanelProps {
  particles: { x: number; y: number }[];
  gridN: number;
  label: string;
  subtitle: string;
}

function DensityPanel({ particles, gridN, label, subtitle }: PanelProps) {
  const theme = useCanvasTheme();
  const canvasRef = useRef<HTMLCanvasElement>(null);

  const draw = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const size = canvas.width;
    const dpr = window.devicePixelRatio || 1;
    const cssSize = size / dpr;

    ctx.clearRect(0, 0, size, size);

    // Compute density per cell
    const cellSize = 1 / gridN;
    const counts = Array.from({ length: gridN * gridN }, () => 0);
    for (const p of particles) {
      const col = Math.min(gridN - 1, Math.floor(p.x / cellSize));
      const row = Math.min(gridN - 1, Math.floor(p.y / cellSize));
      counts[row * gridN + col]++;
    }
    const maxCount = Math.max(...counts, 1);

    // Draw density-coloured cells
    const pxCell = cssSize / gridN;
    for (let r = 0; r < gridN; r++) {
      for (let c = 0; c < gridN; c++) {
        const frac = counts[r * gridN + c] / maxCount;
        // Map fraction to colour
        let color: string;
        if (frac > 0.7) color = theme.colors.red;
        else if (frac > 0.35) color = theme.colors.amber;
        else color = theme.colors.blue;
        ctx.globalAlpha = 0.12 + frac * 0.22;
        ctx.fillStyle = color;
        ctx.fillRect(c * pxCell * dpr, r * pxCell * dpr, pxCell * dpr, pxCell * dpr);
      }
    }
    ctx.globalAlpha = 1;

    // Grid lines
    ctx.strokeStyle = theme.grid;
    ctx.lineWidth = dpr;
    for (let i = 0; i <= gridN; i++) {
      const pos = i * pxCell * dpr;
      ctx.beginPath();
      ctx.moveTo(pos, 0);
      ctx.lineTo(pos, size);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(0, pos);
      ctx.lineTo(size, pos);
      ctx.stroke();
    }

    // Particles
    ctx.fillStyle = theme.colors.blue;
    const radius = Math.max(1.2, 2.5 * dpr);
    for (const p of particles) {
      ctx.beginPath();
      ctx.arc(p.x * cssSize * dpr, p.y * cssSize * dpr, radius, 0, Math.PI * 2);
      ctx.fill();
    }
  }, [particles, gridN, theme]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    const cssSize = 180;
    canvas.width = cssSize * dpr;
    canvas.height = cssSize * dpr;
    canvas.style.width = `${cssSize}px`;
    canvas.style.height = `${cssSize}px`;
    draw();
  }, [draw]);

  return (
    <div className="flex flex-col items-center gap-2">
      <SimulationCanvas aria-label={label} ref={canvasRef} />
      <div className="text-center">
        <div className="text-sm font-medium text-[var(--text-strong)]">{label}</div>
        <div className="text-xs text-[var(--text-muted)]">{subtitle}</div>
      </div>
    </div>
  );
}

export default function DensityFluctuations({}: SimulationComponentProps) {
  const [seed] = useState(42);

  const particles = React.useMemo(() => {
    const rng = seededRandom(seed);
    return Array.from({ length: PARTICLE_COUNT }, () => ({
      x: rng(),
      y: rng(),
    }));
  }, [seed]);

  return (
    <SimulationPanel title="The Continuum Approximation" caption="Each panel averages the same particle field over cells of a different size.">
      <SimulationMain scaleMode="contain">
        <div className="flex flex-wrap justify-center gap-6">
          <DensityPanel particles={particles} gridN={20} label="Fine scale" subtitle="Large fluctuations" />
          <DensityPanel particles={particles} gridN={8} label="Intermediate" subtitle="Fluctuations reduce" />
          <DensityPanel particles={particles} gridN={3} label="Continuum limit" subtitle="Smooth density" />
        </div>
      </SimulationMain>
      <SimulationLegend items={[{ color: swatch.red, label: 'High density' }, { color: swatch.amber, label: 'Medium' }, { color: swatch.blue, label: 'Low density' }]} />
    </SimulationPanel>
  );
}
