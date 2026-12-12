"use client";

import {
  SimulationPanel,
  SimulationCanvas,
  SimulationMain,
  SimulationNote,
  swatch,
  tint,
} from '@/components/ui/simulation-standard';
import { useCanvasTheme } from '@/lib/use-theme';
import { plotColor, canvasFont } from '@/lib/canvas-theme';
import { useRef, useEffect, useCallback } from 'react';
import type { SimulationComponentProps } from '@/shared/types/simulation';

/**
 * Overview "map" of continuum mechanics showing connections between key concepts.
 * Rendered as a node-link diagram on canvas. Nodes are positioned by hand to
 * reflect the pedagogical flow of the course.
 */

interface Node {
  id: string;
  label: string;
  x: number;
  y: number;
  color: string;
  chapter?: string;
}

interface Edge {
  from: string;
  to: string;
  label?: string;
}

const NODES: Node[] = [
  { id: 'cont', label: 'Continuum\nApproximation', x: 0.12, y: 0.15, color: swatch.blue, chapter: 'Ch 1' },
  { id: 'tens', label: 'Stress &\nStrain Tensors', x: 0.35, y: 0.12, color: swatch.purple, chapter: 'Ch 2-3' },
  { id: 'hook', label: "Hooke's Law\n(Constitutive)", x: 0.55, y: 0.08, color: swatch.green, chapter: 'Ch 3' },
  { id: 'cauc', label: "Cauchy's\nEquation", x: 0.5, y: 0.35, color: swatch.red, chapter: 'Ch 4' },
  { id: 'euler', label: "Euler's\nEquation", x: 0.25, y: 0.52, color: swatch.amber, chapter: 'Ch 5' },
  { id: 'bern', label: "Bernoulli's\nTheorem", x: 0.08, y: 0.65, color: swatch.amber, chapter: 'Ch 5' },
  { id: 'ns', label: 'Navier-\nStokes', x: 0.50, y: 0.55, color: swatch.pink, chapter: 'Ch 6' },
  { id: 'pois', label: 'Pipe &\nChannel Flow', x: 0.75, y: 0.48, color: swatch.pink, chapter: 'Ch 7' },
  { id: 'grav', label: 'Gravity\nWaves', x: 0.30, y: 0.75, color: swatch.cyan, chapter: 'Ch 8' },
  { id: 'stok', label: 'Stokes\n(Creeping) Flow', x: 0.70, y: 0.70, color: swatch.lime, chapter: 'Ch 9' },
  { id: 'weak', label: 'Weak Form\n& FEM', x: 0.88, y: 0.85, color: swatch.orange, chapter: 'Ch 10-11' },
  { id: 'nav', label: 'Navier-Cauchy\n(Elastic)', x: 0.80, y: 0.20, color: swatch.green, chapter: 'Ch 3-4' },
  { id: 'glac', label: 'Glacier\nSimulation', x: 0.55, y: 0.88, color: swatch.orange, chapter: 'Ch 12' },
];

const EDGES: Edge[] = [
  { from: 'cont', to: 'tens', label: 'smooth fields' },
  { from: 'tens', to: 'hook', label: 'linear' },
  { from: 'tens', to: 'cauc', label: 'forces' },
  { from: 'hook', to: 'cauc' },
  { from: 'hook', to: 'nav', label: 'solids' },
  { from: 'cauc', to: 'euler', label: 'inviscid' },
  { from: 'cauc', to: 'ns', label: 'viscous' },
  { from: 'euler', to: 'bern', label: 'steady' },
  { from: 'ns', to: 'pois', label: 'exact' },
  { from: 'ns', to: 'grav', label: 'linearise' },
  { from: 'ns', to: 'stok', label: 'Re\u226a1' },
  { from: 'stok', to: 'weak', label: 'numerics' },
  { from: 'weak', to: 'glac', label: 'apply' },
  { from: 'stok', to: 'glac', label: 'power-law' },
];

export default function UnifiedMap({}: SimulationComponentProps) {
  const theme = useCanvasTheme();
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const containerRef = useRef<HTMLDivElement>(null);

  const draw = useCallback(() => {
    const canvas = canvasRef.current;
    const container = containerRef.current;
    if (!canvas || !container) return;

    const dpr = window.devicePixelRatio || 1;
    // Keep room for the labels when the canvas scales down on narrow screens.
    const w = Math.max(800, container.clientWidth);
    const h = 560;
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    canvas.style.width = `${w}px`;
    canvas.style.height = `${h}px`;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, h);

    const radius = 38;
    const pad = 50;
    const pw = w - 2 * pad;
    const ph = h - 2 * pad;

    const nodeMap = new Map<string, Node>();
    for (const n of NODES) nodeMap.set(n.id, n);

    // Draw edges
    for (const e of EDGES) {
      const from = nodeMap.get(e.from);
      const to = nodeMap.get(e.to);
      if (!from || !to) continue;

      const x0 = pad + from.x * pw;
      const y0 = pad + from.y * ph;
      const x1 = pad + to.x * pw;
      const y1 = pad + to.y * ph;

      // Stop at the circle boundaries so lines never cross the node labels.
      const angle = Math.atan2(y1 - y0, x1 - x0);
      const dx = radius * Math.cos(angle);
      const dy = radius * Math.sin(angle);
      const headX = x1 - dx;
      const headY = y1 - dy;
      ctx.strokeStyle = theme.axis;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(x0 + dx, y0 + dy);
      ctx.lineTo(headX, headY);
      ctx.stroke();

      // Arrowhead
      const arrowLen = 8;
      ctx.fillStyle = theme.axis;
      ctx.beginPath();
      ctx.moveTo(headX, headY);
      ctx.lineTo(headX - arrowLen * Math.cos(angle - 0.4), headY - arrowLen * Math.sin(angle - 0.4));
      ctx.lineTo(headX - arrowLen * Math.cos(angle + 0.4), headY - arrowLen * Math.sin(angle + 0.4));
      ctx.closePath();
      ctx.fill();

      // Edge label
      if (e.label) {
        const mx = (x0 + x1) / 2;
        const my = (y0 + y1) / 2;
        ctx.fillStyle = theme.text;
        ctx.font = canvasFont(10);
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        const vertical = x0 === x1;
        const tx = vertical ? mx + 26 : mx;
        const ty = vertical ? my : my - 10;
        ctx.strokeStyle = theme.bg;
        ctx.lineWidth = 3;
        ctx.strokeText(e.label, tx, ty);
        ctx.fillText(e.label, tx, ty);
      }
    }

    // Draw nodes
    for (const n of NODES) {
      const x = pad + n.x * pw;
      const y = pad + n.y * ph;

      // Background circle
      ctx.fillStyle = tint(plotColor(theme, n.color), 0.125);
      ctx.strokeStyle = plotColor(theme, n.color);
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(x, y, radius, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      // Label
      ctx.fillStyle = theme.textStrong;
      ctx.font = canvasFont(10, 600);
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      const lines = n.label.split('\n');
      lines.forEach((line, i) => {
        ctx.fillText(line, x, y + (i - (lines.length - 1) / 2) * 12, 2 * radius - 6);
      });

      // Chapter tag
      if (n.chapter) {
        ctx.fillStyle = theme.text;
        ctx.font = canvasFont(9);
        ctx.fillText(n.chapter, x, y + 21);
      }
    }
  }, [theme]);

  useEffect(() => {
    draw();
    const container = containerRef.current;
    if (!container) return;
    const ro = new ResizeObserver(draw);
    ro.observe(container);
    return () => ro.disconnect();
  }, [draw]);

  return (
    <SimulationPanel title="The Map of Continuum Mechanics" caption="How the key concepts connect. Every path starts from the continuum approximation, passes through tensors and Cauchy's equation, then branches into solids, inviscid flow, viscous flow, and numerical methods.">
      <SimulationMain scaleMode="contain">
        <div ref={containerRef} style={{ width: '100%' }}>
          <SimulationCanvas aria-label="Connections between continuum mechanics models" ref={canvasRef} />
        </div>
      </SimulationMain>
      <SimulationNote>
        Arrows show the logical dependency between topics. The constitutive law
        (Hooke&apos;s law for solids, Newtonian viscosity for fluids) is the fork
        that separates the elastic and fluid branches.
      </SimulationNote>
    </SimulationPanel>
  );
}
