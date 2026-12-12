"use client";

import {
  SimulationPanel,
  SimulationCanvas,
  SimulationConfig,
  SimulationMain,
  SimulationNote,
  SimulationLabel,
  Slider,
  tint,
} from '@/components/ui/simulation-standard';
import { useCanvasTheme } from '@/lib/use-theme';
import { canvasFont } from '@/lib/canvas-theme';
import { useState, useMemo, useRef, useEffect, useCallback } from 'react';
import type { SimulationComponentProps } from '@/shared/types/simulation';

/**
 * Floating body stability visualisation. Shows a rectangular cross-section
 * floating in water. Adjusting the density ratio changes the draft (submersion),
 * and a tilt slider reveals the metacentric restoring torque. The buoyancy
 * centre, centre of gravity, and metacentre are drawn to illustrate stability.
 */

export default function ArchimedesStability({}: SimulationComponentProps) {
  const theme = useCanvasTheme();
  const [densityRatio, setDensityRatio] = useState(0.6); // rho_obj / rho_water
  const [tiltDeg, setTiltDeg] = useState(0);
  const [bodyWidth, setBodyWidth] = useState(2.0);
  const bodyHeight = 2.0;
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const containerRef = useRef<HTMLDivElement>(null);

  const draw = useCallback(() => {
    const canvas = canvasRef.current;
    const container = containerRef.current;
    if (!canvas || !container) return;

    const dpr = window.devicePixelRatio || 1;
    const w = container.clientWidth;
    const h = Math.min(440, w * 0.65);
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    canvas.style.width = `${w}px`;
    canvas.style.height = `${h}px`;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, h);

    const scale = Math.min(w, h) * 0.14;
    const cx = w / 2;
    const waterY = h * 0.55; // waterline y-pixel

    // Draft: fraction of body submerged = density ratio
    const draft = densityRatio * bodyHeight;
    const freeboard = bodyHeight - draft;
    const bw = bodyWidth;
    const bh = bodyHeight;
    const theta = (tiltDeg * Math.PI) / 180;

    // Body corners (centered at body geometric center, which is at waterline offset)
    // The body's geometric center is at waterY - (freeboard - bh/2)*scale
    const bodyCY = waterY - (freeboard - bh / 2) * scale;
    const bodyCX = cx;

    // Centre of gravity (geometric center of uniform body)
    const gX = bodyCX;
    const gY = bodyCY;

    // Centre of buoyancy (geometric center of submerged part)
    // For untilted: at depth draft/2 below waterline
    const bCenterY = waterY + (draft / 2) * scale;

    // Metacentric height: BM = I / V_sub, I = bw^3 * L / 12, V = bw * draft * L
    // BM = bw^2 / (12 * draft)
    const BM = (bw * bw) / (12 * draft);
    // KB = draft / 2 (from keel to B)
    // KG = bh / 2 (from keel to G, keel is bottom of body)
    const KB = draft / 2;
    const KG = bh / 2;
    const GM = KB + BM - KG;

    // Water background
    ctx.fillStyle = tint(theme.colors.blue, 0.08);
    ctx.fillRect(0, waterY, w, h - waterY);

    // Waterline
    ctx.strokeStyle = tint(theme.colors.blue, 0.5);
    ctx.lineWidth = 1.5;
    ctx.setLineDash([6, 4]);
    ctx.beginPath();
    ctx.moveTo(0, waterY);
    ctx.lineTo(w, waterY);
    ctx.stroke();
    ctx.setLineDash([]);

    // Draw body (rotated)
    ctx.save();
    ctx.translate(bodyCX, bodyCY);
    ctx.rotate(-theta);

    // Body rectangle
    const rx = -bw / 2 * scale;
    const ry = -bh / 2 * scale;
    const rw = bw * scale;
    const rh = bh * scale;

    ctx.fillStyle = tint(theme.colors.amber, 0.25);
    ctx.strokeStyle = theme.colors.amber;
    ctx.lineWidth = 2;
    ctx.fillRect(rx, ry, rw, rh);
    ctx.strokeRect(rx, ry, rw, rh);

    ctx.restore();

    // Draw G (centre of gravity)
    ctx.fillStyle = theme.colors.red;
    ctx.beginPath();
    ctx.arc(gX, gY, 5, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = theme.series[1];
    ctx.font = canvasFont(12, 600);
    ctx.textAlign = 'left';
    ctx.fillText('G', gX + 8, gY + 4);

    // Draw B (centre of buoyancy)
    ctx.fillStyle = theme.colors.blue;
    ctx.beginPath();
    ctx.arc(bodyCX, bCenterY, 5, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = theme.series[3];
    ctx.fillText('B', bodyCX + 8, bCenterY + 4);

    // Draw M (metacentre) — BM above B
    const mY = bCenterY - BM * scale;
    ctx.fillStyle = theme.colors.green;
    ctx.beginPath();
    ctx.arc(bodyCX, mY, 5, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = theme.series[5];
    ctx.fillText('M', bodyCX - 19, mY + 4);

    // Dashed line from B to M
    ctx.strokeStyle = tint(theme.colors.gray, 0.4);
    ctx.lineWidth = 1;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(bodyCX, bCenterY);
    ctx.lineTo(bodyCX, mY);
    ctx.stroke();
    ctx.setLineDash([]);

    // Info
    ctx.fillStyle = theme.text;
    ctx.font = canvasFont(12);
    ctx.textAlign = 'left';
    const info = [
      `Draft = ${draft.toFixed(2)} m`,
      `GM = ${GM.toFixed(3)} m  (${GM > 0 ? 'stable' : 'unstable'})`,
      `Tilt = ${tiltDeg.toFixed(1)}\u00b0`,
    ];
    info.forEach((txt, i) => ctx.fillText(txt, 12, 20 + i * 18));

    // Stability indicator
    if (GM < 0) {
      ctx.fillStyle = theme.series[1];
      ctx.font = canvasFont(14, 600);
      ctx.textAlign = 'center';
      ctx.fillText('UNSTABLE (G above M)', w / 2, h - 12);
    }
  }, [densityRatio, tiltDeg, bodyWidth, bodyHeight, theme]);

  const deps = useMemo(() => ({ densityRatio, tiltDeg, bodyWidth }), [densityRatio, tiltDeg, bodyWidth]);

  useEffect(() => {
    draw();
    const container = containerRef.current;
    if (!container) return;
    const ro = new ResizeObserver(draw);
    ro.observe(container);
    return () => ro.disconnect();
  }, [draw, deps]);

  return (
    <SimulationPanel title="Archimedes' Principle and Floating Stability" caption="The submerged volume fraction equals the density ratio ρbody/ρwater. For small tilts the body is stable if its metacentre lies above its centre of gravity.">
      <SimulationConfig>
        <div>
          <SimulationLabel>
            Density ratio: {densityRatio.toFixed(2)}
          </SimulationLabel>
          <Slider min={0.1} max={0.95} step={0.01} value={[densityRatio]}
            onValueChange={([v]) => setDensityRatio(v)} className="w-full" />
        </div>
        <div>
          <SimulationLabel>
            Body width: {bodyWidth.toFixed(1)} m
          </SimulationLabel>
          <Slider min={0.5} max={4} step={0.1} value={[bodyWidth]}
            onValueChange={([v]) => setBodyWidth(v)} className="w-full" />
        </div>
        <div>
          <SimulationLabel>
            Tilt angle: {tiltDeg.toFixed(1)}&deg;
          </SimulationLabel>
          <Slider min={-30} max={30} step={0.5} value={[tiltDeg]}
            onValueChange={([v]) => setTiltDeg(v)} className="w-full" />
        </div>
      </SimulationConfig>
      <SimulationMain scaleMode="contain">
        <div ref={containerRef} style={{ width: '100%' }}>
          <SimulationCanvas aria-label="Floating body, center of gravity and buoyancy" ref={canvasRef} />
        </div>
      </SimulationMain>
      <SimulationNote>
        G = centre of gravity (red), B = centre of buoyancy (blue), M = metacentre (green).
        Stability requires GM &gt; 0, i.e. M above G. Try making the body narrower until it becomes unstable.
      </SimulationNote>
    </SimulationPanel>
  );
}
