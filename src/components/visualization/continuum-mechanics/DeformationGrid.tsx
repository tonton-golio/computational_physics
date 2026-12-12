'use client';

import {
  SimulationPanel,
  SimulationCanvas,
  SimulationSettings,
  SimulationConfig,
  SimulationMain,
  SimulationNote,
  SimulationLabel,
  SimulationToggle,
  Slider,
  tint,
} from '@/components/ui/simulation-standard';
import { useCanvasTheme } from '@/lib/use-theme';
import { canvasFont } from '@/lib/canvas-theme';
import { useState } from 'react';
import { useCanvasPlot } from '@/lib/use-canvas-plot';
import type { SimulationComponentProps } from '@/shared/types/simulation';

/**
 * Shows a 2D grid deformed by different strain states: pure shear, simple shear,
 * uniaxial extension, and biaxial extension. Sliders control the strain components.
 * The grid is rendered directly on a canvas for pixel-perfect control.
 */

const GRID_N = 10;

export default function DeformationGrid({}: SimulationComponentProps) {
  const theme = useCanvasTheme();
  const [exx, setExx] = useState(0.0);
  const [eyy, setEyy] = useState(0.0);
  const [exy, setExy] = useState(0.0);
  const [preset, setPreset] = useState('custom');

  const presets: Record<string, [number, number, number, string]> = {
    'uniaxial-x': [0.3, 0, 0, 'Uniaxial extension (x)'],
    'uniaxial-y': [0, 0.3, 0, 'Uniaxial extension (y)'],
    biaxial: [0.2, 0.2, 0, 'Biaxial extension'],
    'pure-shear': [0.2, -0.2, 0, 'Pure shear'],
    'simple-shear': [0, 0, 0.3, 'Simple shear'],
    custom: [exx, eyy, exy, 'Custom'],
  };

  const applyPreset = (key: string) => {
    setPreset(key);
    if (key !== 'custom') {
      const [a, b, c] = presets[key];
      setExx(a);
      setEyy(b);
      setExy(c);
    }
  };

  const { canvasRef, containerRef } = useCanvasPlot((ctx, w, h) => {
    const cx = w / 2;
    const cy = h / 2;
    // At the slider limits the transformed unit square spans at most 2 by 1.5.
    // Keep this scale fixed so stretching a cell never shrinks the reference.
    const scale = Math.max(1, Math.min((w - 36) / 2, (h - 40) / 1.5));

    function grid(stretchX: number, stretchY: number, shear: number) {
      // The deformation is affine, so the two endpoints determine each line.
      function point(x: number, y: number): [number, number] {
        return [cx + scale * (stretchX * x + shear * y), cy - scale * stretchY * y];
      }
      ctx.beginPath();
      for (let i = 0; i <= GRID_N; i++) {
        const t = i / GRID_N - 0.5;
        ctx.moveTo(...point(-0.5, t));
        ctx.lineTo(...point(0.5, t));
        ctx.moveTo(...point(t, -0.5));
        ctx.lineTo(...point(t, 0.5));
      }
      ctx.stroke();
    }

    ctx.strokeStyle = tint(theme.colors.gray, 0.6);
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 3]);
    grid(1, 1, 0);
    ctx.setLineDash([]);
    ctx.strokeStyle = theme.colors.blue;
    ctx.lineWidth = 1.5;
    grid(1 + exx, 1 + eyy, exy);

    ctx.fillStyle = theme.colors.red;
    ctx.beginPath();
    ctx.arc(cx, cy, 4, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = theme.text;
    ctx.font = canvasFont(12);
    ctx.textAlign = 'center';
    ctx.fillText('x', cx + 0.75 * scale + 10, cy + 4);
    ctx.fillText('y', cx, cy - 0.75 * scale - 8);
  });

  return (
    <SimulationPanel
      title="2D Deformation Grid"
      caption="Apply strain components to deform a regular grid. The dashed grid marks the original positions. Solid blue lines show where the material moves."
    >
      <SimulationSettings>
        <SimulationToggle
          options={Object.entries(presets)
            .filter(([k]) => k !== 'custom')
            .map(([key, [, , , label]]) => ({
              label: label as string,
              value: key,
            }))}
          value={preset}
          onChange={(v) => applyPreset(v)}
        />
      </SimulationSettings>
      <SimulationConfig>
        <div>
          <SimulationLabel>
            &epsilon;<sub>xx</sub>: {exx.toFixed(2)}
          </SimulationLabel>
          <Slider
            min={-0.5}
            max={0.5}
            step={0.01}
            value={[exx]}
            onValueChange={([v]) => {
              setExx(v);
              setPreset('custom');
            }}
            className="w-full"
          />
        </div>
        <div>
          <SimulationLabel>
            &epsilon;<sub>yy</sub>: {eyy.toFixed(2)}
          </SimulationLabel>
          <Slider
            min={-0.5}
            max={0.5}
            step={0.01}
            value={[eyy]}
            onValueChange={([v]) => {
              setEyy(v);
              setPreset('custom');
            }}
            className="w-full"
          />
        </div>
        <div>
          <SimulationLabel>
            &gamma;<sub>xy</sub> (shear): {exy.toFixed(2)}
          </SimulationLabel>
          <Slider
            min={-0.5}
            max={0.5}
            step={0.01}
            value={[exy]}
            onValueChange={([v]) => {
              setExy(v);
              setPreset('custom');
            }}
            className="w-full"
          />
        </div>
      </SimulationConfig>
      <SimulationMain scaleMode="contain">
        <div ref={containerRef} className="plot w-full" style={{ height: 'min(90cqi, 500px)' }}>
          <SimulationCanvas
            aria-label="Reference and deformed grids"
            ref={canvasRef}
            className="h-full w-full"
          />
        </div>
      </SimulationMain>
      <SimulationNote>
        Simple shear shifts x by γ<sub>xy</sub> y and leaves y unchanged. The pure shear preset
        stretches one axis and compresses the other.
      </SimulationNote>
    </SimulationPanel>
  );
}
