"use client";

import {
  SimulationPanel,
  SimulationCanvas,
  SimulationSettings,
  SimulationConfig,
  SimulationMain,
  SimulationLabel,
  SimulationButton,
  SimulationPlayButton,
  Slider,
  tint,
} from '@/components/ui/simulation-standard';
import { useCanvasTheme } from '@/lib/use-theme';
import { canvasFont } from '@/lib/canvas-theme';
import { useState, useRef, useEffect, useCallback } from 'react';
import type { SimulationComponentProps } from '@/shared/types/simulation';

/**
 * Visualises P-wave (longitudinal / compressional) vs S-wave (transverse / shear)
 * particle motion in a material. Each dot represents a material point; its
 * displacement is shown in real time to illustrate the fundamental difference
 * between the two seismic wave modes.
 */

const ROWS = 8;
const COLS = 20;

export default function PSWaveAnimation({}: SimulationComponentProps) {
  const theme = useCanvasTheme();
  const [frequency, setFrequency] = useState(1.5);
  const [amplitude, setAmplitude] = useState(0.35);
  const [isPlaying, setIsPlaying] = useState(true);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const containerRef = useRef<HTMLDivElement>(null);
  const timeRef = useRef(0);
  const animRef = useRef<number | null>(null);
  const lastTsRef = useRef(0);

  const draw = useCallback(() => {
    const canvas = canvasRef.current;
    const container = containerRef.current;
    if (!canvas || !container) return;

    const dpr = window.devicePixelRatio || 1;
    const w = container.clientWidth;
    const h = Math.min(420, w * 0.6);
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    canvas.style.width = `${w}px`;
    canvas.style.height = `${h}px`;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, h);

    const t = timeRef.current;
    const omega = 2 * Math.PI * frequency;
    const k = omega / 2; // wave number (arbitrary normalised speed)
    const pad = 30;
    const panelH = (h - 3 * pad) / 2;
    const spacingX = (w - 2 * pad) / (COLS - 1);
    const spacingY = panelH / (ROWS + 1);
    const dotR = Math.max(2.5, spacingX * 0.15);
    const A = amplitude * spacingX * 0.8;

    // Labels
    ctx.fillStyle = theme.text;
    ctx.font = canvasFont(13, 600);
    ctx.textAlign = 'left';
    ctx.fillText('P-wave (longitudinal)', pad, pad - 8);
    ctx.fillText('S-wave (transverse)', pad, pad + panelH + pad - 8);

    // Arrow showing propagation direction
    ctx.strokeStyle = tint(theme.colors.gray, 0.5);
    ctx.lineWidth = 1;
    for (const yOff of [pad + panelH + 6, pad + 2 * panelH + pad + 6]) {
      ctx.beginPath();
      ctx.moveTo(pad, yOff);
      ctx.lineTo(w - pad, yOff);
      ctx.stroke();
      // arrowhead
      ctx.beginPath();
      ctx.moveTo(w - pad, yOff);
      ctx.lineTo(w - pad - 8, yOff - 4);
      ctx.lineTo(w - pad - 8, yOff + 4);
      ctx.closePath();
      ctx.fillStyle = tint(theme.colors.gray, 0.5);
      ctx.fill();
    }

    // Draw P-wave particles
    for (let r = 0; r < ROWS; r++) {
      for (let c = 0; c < COLS; c++) {
        const x0 = pad + c * spacingX;
        const y0 = pad + (r + 1) * spacingY;
        const phase = k * (c / (COLS - 1)) * 10 - omega * t;
        const dx = A * Math.sin(phase);
        // Rest position (faint)
        ctx.fillStyle = tint(theme.colors.gray, 0.15);
        ctx.beginPath();
        ctx.arc(x0, y0, dotR * 0.6, 0, Math.PI * 2);
        ctx.fill();
        // Displaced position
        ctx.fillStyle = theme.colors.blue;
        ctx.beginPath();
        ctx.arc(x0 + dx, y0, dotR, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // Draw S-wave particles
    const yBase = pad + panelH + pad;
    for (let r = 0; r < ROWS; r++) {
      for (let c = 0; c < COLS; c++) {
        const x0 = pad + c * spacingX;
        const y0 = yBase + (r + 1) * spacingY;
        const phase = k * (c / (COLS - 1)) * 10 - omega * t;
        const dy = A * Math.sin(phase);
        // Rest position (faint)
        ctx.fillStyle = tint(theme.colors.gray, 0.15);
        ctx.beginPath();
        ctx.arc(x0, y0, dotR * 0.6, 0, Math.PI * 2);
        ctx.fill();
        // Displaced position
        ctx.fillStyle = theme.colors.green;
        ctx.beginPath();
        ctx.arc(x0, y0 + dy, dotR, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }, [frequency, amplitude, theme]);

  const animate = useCallback((ts: number) => {
    if (lastTsRef.current === 0) lastTsRef.current = ts;
    const dt = (ts - lastTsRef.current) / 1000;
    lastTsRef.current = ts;
    timeRef.current += dt;
    draw();
    animRef.current = requestAnimationFrame(animate);
  }, [draw]);

  useEffect(() => {
    if (isPlaying) {
      lastTsRef.current = 0;
      animRef.current = requestAnimationFrame(animate);
    } else {
      if (animRef.current) cancelAnimationFrame(animRef.current);
      animRef.current = null;
      draw();
    }
    return () => { if (animRef.current) cancelAnimationFrame(animRef.current); };
  }, [isPlaying, animate, draw]);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;
    const ro = new ResizeObserver(() => draw());
    ro.observe(container);
    return () => ro.disconnect();
  }, [draw]);

  return (
    <SimulationPanel title="P-wave vs S-wave Particle Motion" caption="P-waves displace particles parallel to the propagation direction (compression/rarefaction). S-waves displace particles perpendicular to propagation (shear). Faint dots show rest positions.">
      <SimulationSettings>
        <SimulationPlayButton isRunning={isPlaying} onToggle={() => setIsPlaying(!isPlaying)} />
        <SimulationButton
          onClick={() => { timeRef.current = 0; if (!isPlaying) draw(); }}
        >Reset</SimulationButton>
      </SimulationSettings>
      <SimulationConfig>
        <div>
          <SimulationLabel>
            Frequency: {frequency.toFixed(1)}
          </SimulationLabel>
          <Slider min={0.5} max={4} step={0.1} value={[frequency]}
            onValueChange={([v]) => setFrequency(v)} className="w-full" />
        </div>
        <div>
          <SimulationLabel>
            Amplitude: {amplitude.toFixed(2)}
          </SimulationLabel>
          <Slider min={0.1} max={0.6} step={0.01} value={[amplitude]}
            onValueChange={([v]) => setAmplitude(v)} className="w-full" />
        </div>
      </SimulationConfig>
      <SimulationMain scaleMode="contain">
        <div ref={containerRef} style={{ width: '100%' }}>
          <SimulationCanvas aria-label="Longitudinal and transverse particle displacement" ref={canvasRef} />
        </div>
      </SimulationMain>
    </SimulationPanel>
  );
}
