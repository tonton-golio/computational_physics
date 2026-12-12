"use client";

import {
  SimulationPanel,
  SimulationCanvas,
  SimulationNote,
  SimulationResults,
  SimulationReadout,
  SimulationSettings,
  SimulationConfig,
  SimulationMain,
  SimulationLabel,
  SimulationButton,
  Slider,
  tint,
} from '@/components/ui/simulation-standard';
import { useCanvasTheme } from '@/lib/use-theme';
import { canvasFont } from '@/lib/canvas-theme';
import { setupCanvasDpi } from '@/lib/canvas-utils';

import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { SimulationComponentProps } from '@/shared/types/simulation';

type Activation = 'relu' | 'sigmoid';

interface LayerConfig {
  size: number;
  activation: Activation;
  detached: boolean;
}

const LAYER_DEFAULTS: LayerConfig[] = [
  { size: 2, activation: 'relu', detached: false },
  { size: 4, activation: 'relu', detached: false },
  { size: 4, activation: 'relu', detached: false },
  { size: 1, activation: 'relu', detached: false },
];

// Illustrate a product of local sensitivities without constructing weight matrices.
export function gradientMagnitudes(layers: LayerConfig[], outputGradient: number): number[] {
  const gradients = new Array<number>(layers.length);
  gradients[layers.length - 1] = outputGradient;

  for (let i = layers.length - 2; i >= 0; i--) {
    const next = layers[i + 1];
    const meanSlope = next.activation === 'relu' ? 0.5 : 0.2;
    gradients[i] = layers[i].detached
      ? 0
      : gradients[i + 1] * meanSlope * Math.sqrt(next.size / 4);
  }

  return gradients;
}

export default function BackpropBlameGame({}: SimulationComponentProps): React.ReactElement {
  const theme = useCanvasTheme();
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [outputGradient, setOutputGradient] = useState(1.0);
  const [layers, setLayers] = useState<LayerConfig[]>(LAYER_DEFAULTS.map((l) => ({ ...l })));
  const [animPhase, setAnimPhase] = useState(0); // 0-1 for backward flow animation
  const rafRef = useRef<number>(0);
  const timeoutRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  const gradients = useMemo(
    () => gradientMagnitudes(layers, outputGradient),
    [layers, outputGradient],
  );

  const toggleActivation = useCallback(
    (layerIdx: number) => {
      if (layerIdx === 0 || layerIdx === layers.length - 1) return; // don't toggle input/output
      setLayers((prev) =>
        prev.map((l, i) =>
          i === layerIdx
            ? { ...l, activation: l.activation === 'relu' ? 'sigmoid' : 'relu' }
            : l,
        ),
      );
    },
    [layers.length],
  );

  const toggleDetach = useCallback((layerIdx: number) => {
    setLayers((prev) =>
      prev.map((l, i) => (i === layerIdx ? { ...l, detached: !l.detached } : l)),
    );
  }, []);

  // Animate backward flow
  useEffect(() => {
    let start: number | null = null;
    const duration = 2000;

    const tick = (ts: number) => {
      if (start === null) start = ts;
      const elapsed = ts - start;
      const phase = Math.min(1, elapsed / duration);
      setAnimPhase(phase);

      if (phase < 1) {
        rafRef.current = requestAnimationFrame(tick);
      } else {
        // Restart after a pause
        timeoutRef.current = setTimeout(() => {
          start = null;
          rafRef.current = requestAnimationFrame(tick);
        }, 1000);
      }
    };

    rafRef.current = requestAnimationFrame(tick);
    return () => {
      cancelAnimationFrame(rafRef.current);
      if (timeoutRef.current) clearTimeout(timeoutRef.current);
    };
  }, []);

  // Draw the network
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const W = 700, H = 280;
    const ctx = setupCanvasDpi(canvas, W, H);
    if (!ctx) return;

    const nLayers = layers.length;
    const layerSpacing = W / (nLayers + 1);
    const maxNeurons = Math.max(...layers.map((l) => l.size));
    const neuronRadius = Math.min(22, (H - 80) / (maxNeurons * 2 + 2));

    // Compute neuron positions
    const positions: { x: number; y: number }[][] = layers.map((layer, li) => {
      const x = layerSpacing * (li + 1);
      return Array.from({ length: layer.size }, (_, ni) => {
        const totalHeight = (layer.size - 1) * neuronRadius * 2.8;
        const y = H / 2 - totalHeight / 2 + ni * neuronRadius * 2.8;
        return { x, y };
      });
    });

    // Draw connections with gradient coloring
    for (let li = 0; li < nLayers - 1; li++) {
      const gradMag = gradients[li];
      const normalizedGrad = Math.min(1, Math.abs(gradMag) / outputGradient);
      const backwardProgress = 1 - (li + 1) / nLayers;

      // Show arrows flowing backward during animation
      const showArrow = animPhase >= backwardProgress;
      const alpha = showArrow ? Math.min(1, normalizedGrad * 2 + 0.1) : 0.15;
      const width = showArrow ? Math.max(1, normalizedGrad * 6) : 1;

      for (const src of positions[li]) {
        for (const dst of positions[li + 1]) {
          // Connection line
          ctx.strokeStyle = showArrow ? theme.series[3] : theme.axis;
          ctx.globalAlpha = showArrow ? alpha : 0.45;
          ctx.lineWidth = width;
          ctx.beginPath();
          ctx.moveTo(src.x + neuronRadius, src.y);
          ctx.lineTo(dst.x - neuronRadius, dst.y);
          ctx.stroke();
          ctx.globalAlpha = 1;

          // Backward arrow indicator
          if (showArrow && normalizedGrad > 0.05) {
            const progress = Math.min(1, (animPhase - backwardProgress) * nLayers);
            const arrowX = dst.x - neuronRadius - (dst.x - src.x - 2 * neuronRadius) * progress;
            const arrowY = dst.y - (dst.y - src.y) * progress;

            ctx.fillStyle = tint(theme.colors.red, alpha);
            ctx.beginPath();
            ctx.arc(arrowX, arrowY, Math.max(2, width), 0, Math.PI * 2);
            ctx.fill();
          }
        }
      }
    }

    // Draw neurons
    for (let li = 0; li < nLayers; li++) {
      const layer = layers[li];
      const gradMag = gradients[li];
      const normalizedGrad = Math.min(1, Math.abs(gradMag) / outputGradient);

      for (let ni = 0; ni < layer.size; ni++) {
        const { x, y } = positions[li][ni];

        // Glow effect based on gradient magnitude
        if (normalizedGrad > 0.1 && animPhase > (1 - (li + 1) / nLayers)) {
          const gradient = ctx.createRadialGradient(x, y, neuronRadius, x, y, neuronRadius * 2);
          gradient.addColorStop(0, tint(theme.colors.cyan, normalizedGrad * 0.3));
          gradient.addColorStop(1, tint(theme.colors.cyan, 0));
          ctx.fillStyle = gradient;
          ctx.beginPath();
          ctx.arc(x, y, neuronRadius * 2, 0, Math.PI * 2);
          ctx.fill();
        }

        // Neuron circle
        const isOutput = li === nLayers - 1;
        const isInput = li === 0;
        ctx.fillStyle = layer.detached
          ? theme.colors.gray
          : isOutput
            ? theme.colors.red
            : isInput
              ? theme.colors.blue
              : layer.activation === 'sigmoid'
                ? theme.colors.amber
                : theme.colors.green;
        ctx.beginPath();
        ctx.arc(x, y, neuronRadius, 0, Math.PI * 2);
        ctx.fill();

        // Label
        ctx.fillStyle = theme.bg;
        ctx.font = canvasFont(Math.max(10, neuronRadius * 0.6), 600);
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        const label = isInput ? 'x' : isOutput ? 'y' : layer.activation === 'relu' ? 'R' : 'S';
        ctx.fillText(label, x, y);
      }

      // Layer label
      ctx.fillStyle = theme.text;
      ctx.font = canvasFont(11);
      ctx.textAlign = 'center';
      const layerLabels = ['Input', 'Hidden 1', 'Hidden 2', 'Output'];
      ctx.fillText(layerLabels[li] || `Layer ${li}`, positions[li][0].x, H - 12);

      // Gradient magnitude
      if (li < nLayers - 1) {
        ctx.fillStyle = Math.abs(gradMag) < 0.05 ? theme.series[1] : theme.text;
        ctx.font = canvasFont(10);
        ctx.fillText(`|g|=${Math.abs(gradMag).toFixed(3)}`, positions[li][0].x, 14);
      }
    }
  }, [layers, gradients, outputGradient, animPhase, theme]);

  const detached = layers.some((layer) => layer.detached);

  return (
    <SimulationPanel title="Backpropagation: The Blame Game">
      <SimulationSettings>
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          <div className="flex flex-wrap gap-2">
            {layers.slice(1, -1).map((l, i) => (
              <SimulationButton
                key={i}
                variant={l.activation === 'relu' ? 'primary' : 'secondary'}
                onClick={() => toggleActivation(i + 1)}
              >
                H{i + 1}: {l.activation.toUpperCase()}
              </SimulationButton>
            ))}
          </div>
          <div className="flex flex-wrap gap-2">
            {layers.slice(1, -1).map((l, i) => (
              <SimulationButton
                key={i}
                variant={l.detached ? 'danger' : 'secondary'}
                onClick={() => toggleDetach(i + 1)}
              >
                {l.detached ? 'Reconnect' : 'Detach'} H{i + 1}
              </SimulationButton>
            ))}
          </div>
        </div>
      </SimulationSettings>
      <SimulationConfig>
        <div>
          <SimulationLabel>Output gradient: {outputGradient.toFixed(2)}</SimulationLabel>
          <Slider min={0.1} max={3.0} step={0.1} value={[outputGradient]} onValueChange={([v]) => setOutputGradient(v)} />
        </div>
      </SimulationConfig>

      <SimulationMain scaleMode="contain">
        <SimulationCanvas aria-label="Backpropagation through layers with adjustable activations"
          ref={canvasRef}
          width={700}
          height={280}
          className="w-full"
          style={{ maxWidth: 700 }}
        />

      </SimulationMain>
      <SimulationResults aria-live="polite">
        <SimulationReadout>
          Gradient magnitudes · Input {gradients[0].toFixed(4)} · H1 {gradients[1].toFixed(4)}
          {' · '}H2 {gradients[2].toFixed(4)}
        </SimulationReadout>
      </SimulationResults>
      <SimulationNote>
        <p>
          Switch a hidden layer between ReLU (R) and sigmoid (S). The model uses representative
          slopes of 0.5 and 0.2. Thicker arrows indicate a larger fraction of the output gradient.
        </p>
        <p aria-live="polite">
          {detached
            ? 'Detaching a hidden output stops the gradient there and in earlier layers. Freezing only its weights would still let gradients reach earlier layers.'
            : 'Each layer multiplies the signal by its local sensitivity. Small factors compound over many layers.'}
        </p>
      </SimulationNote>
    </SimulationPanel>
  );
}
