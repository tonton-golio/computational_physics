'use client';

import {
  SimulationPanel,
  SimulationSvg,
  SimulationMain,
  SimulationLegend,
  swatch,
  tint,
} from '@/components/ui/simulation-standard';
import type { SimulationComponentProps } from '@/shared/types/simulation';

function Arrow({
  x1,
  y1,
  x2,
  y2,
  color,
}: {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  color: string;
}) {
  const angle = Math.atan2(y2 - y1, x2 - x1);
  const headLen = 8;
  const ha1 = angle + Math.PI * 0.82;
  const ha2 = angle - Math.PI * 0.82;
  return (
    <g>
      <line x1={x1} y1={y1} x2={x2} y2={y2} stroke={color} strokeWidth={2} />
      <line
        x1={x2}
        y1={y2}
        x2={x2 + headLen * Math.cos(ha1)}
        y2={y2 + headLen * Math.sin(ha1)}
        stroke={color}
        strokeWidth={2}
      />
      <line
        x1={x2}
        y1={y2}
        x2={x2 + headLen * Math.cos(ha2)}
        y2={y2 + headLen * Math.sin(ha2)}
        stroke={color}
        strokeWidth={2}
      />
    </g>
  );
}

/**
 * SVG diagram of a stress tensor cube showing all 9 Cauchy stress components.
 * Renders a 3D-looking cube with labeled arrows for normal and shear stresses.
 */
export default function StressTensorDiagram({}: SimulationComponentProps) {
  // Cube face vertices in isometric-ish projection
  const cx = 260;
  const cy = 200;
  const dx = 80; // half-width along x-axis
  const dy = 80; // half-height along y-axis
  const dz = 60; // shift for z-axis

  // Corner helpers (front face, back face)
  const fl = { x: cx - dx, y: cy + dy }; // front-left
  const fr = { x: cx + dx, y: cy + dy }; // front-right
  const ftl = { x: cx - dx, y: cy - dy }; // front-top-left
  const ftr = { x: cx + dx, y: cy - dy }; // front-top-right

  const bl = { x: fl.x + dz, y: fl.y - dz }; // back-left
  const br = { x: fr.x + dz, y: fr.y - dz }; // back-right
  const btl = { x: ftl.x + dz, y: ftl.y - dz };
  const btr = { x: ftr.x + dz, y: ftr.y - dz };

  const faceStyle = (opacity: number) => ({
    fill: tint(swatch.blue, opacity),
    stroke: tint(swatch.blue, 0.7),
    strokeWidth: 1.5,
  });

  const arrowColor = swatch.amber;
  const shearColor = swatch.green;
  const labelColor = 'var(--text-strong)';
  const subLabelColor = 'var(--text-muted)';

  // Mid-points of visible faces for arrow origins
  const rightFaceMid = {
    x: (fr.x + br.x + btr.x + ftr.x) / 4,
    y: (fr.y + br.y + btr.y + ftr.y) / 4,
  };
  const topFaceMid = {
    x: (ftl.x + ftr.x + btr.x + btl.x) / 4,
    y: (ftl.y + ftr.y + btr.y + btl.y) / 4,
  };
  const frontFaceMid = {
    x: (fl.x + fr.x + ftr.x + ftl.x) / 4,
    y: (fl.y + fr.y + ftr.y + ftl.y) / 4,
  };

  // The first index gives the force direction, the second the outward normal.
  const faces = { x: rightFaceMid, y: topFaceMid, z: frontFaceMid };
  const directions = {
    x: { dx: 50, dy: 0, tx: 6, ty: 5 },
    y: { dx: 0, dy: -50, tx: 4, ty: -5 },
    z: { dx: -39, dy: 39, tx: -22, ty: 10 },
  };

  return (
    <SimulationPanel
      title="Cauchy Stress Tensor"
      caption="Read each pair of subscripts as the force direction followed by the face normal. On the right face, σyx acts along y and σxx pulls along x."
    >
      <SimulationMain scaleMode="contain">
        <SimulationSvg
          label="Normal and shear stress components"
          viewBox="0 0 520 400"
          maxWidth={512}
          maxHeight={380}
        >
          {/* Back faces (partially visible) */}
          <polygon
            points={`${btl.x},${btl.y} ${btr.x},${btr.y} ${br.x},${br.y} ${bl.x},${bl.y}`}
            {...faceStyle(0.06)}
          />
          {/* Top face */}
          <polygon
            points={`${ftl.x},${ftl.y} ${ftr.x},${ftr.y} ${btr.x},${btr.y} ${btl.x},${btl.y}`}
            {...faceStyle(0.15)}
          />
          {/* Right face */}
          <polygon
            points={`${ftr.x},${ftr.y} ${fr.x},${fr.y} ${br.x},${br.y} ${btr.x},${btr.y}`}
            {...faceStyle(0.1)}
          />
          {/* Front face */}
          <polygon
            points={`${fl.x},${fl.y} ${fr.x},${fr.y} ${ftr.x},${ftr.y} ${ftl.x},${ftl.y}`}
            {...faceStyle(0.2)}
          />

          {Object.entries(directions).map(([axis, { dx, dy, tx, ty }]) => (
            <g key={axis}>
              <Arrow x1={80} y1={330} x2={80 + dx} y2={330 + dy} color={swatch.gray} />
              <text
                x={80 + dx + tx}
                y={330 + dy + ty}
                fill={subLabelColor}
                fontSize={14}
                fontStyle="italic"
              >
                {axis}
              </text>
              {Object.entries(faces).map(([normal, { x, y }]) => (
                <g key={normal}>
                  <Arrow
                    x1={x}
                    y1={y}
                    x2={x + dx}
                    y2={y + dy}
                    color={axis === normal ? arrowColor : shearColor}
                  />
                  <text
                    x={x + dx + tx}
                    y={y + dy + ty}
                    fill={labelColor}
                    fontSize={16}
                    fontStyle="italic"
                  >
                    &sigma;
                    <tspan baselineShift="sub" fontSize={12}>
                      {axis}
                      {normal}
                    </tspan>
                  </text>
                </g>
              ))}
            </g>
          ))}
        </SimulationSvg>
      </SimulationMain>
      <SimulationLegend
        items={[
          { color: arrowColor, label: 'Normal stresses' },
          { color: shearColor, label: 'Shear stresses' },
        ]}
      />
    </SimulationPanel>
  );
}
