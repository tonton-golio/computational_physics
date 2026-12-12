"use client";

import { useState, useMemo } from 'react';
import { Slider } from '@/components/ui/slider';
import { CanvasChart } from '@/components/ui/canvas-chart';
import { SimulationPanel, SimulationConfig, SimulationResults, SimulationLabel } from '@/components/ui/simulation-panel';
import { SimulationMain } from '@/components/ui/simulation-main';
import type { SimulationComponentProps } from '@/shared/types/simulation';

/**
 * Demonstrate aliasing in action. A high-frequency sine wave sampled at
 * different rates. When below Nyquist, the aliased low-frequency wave appears.
 */
export default function AliasingSlider({}: SimulationComponentProps) {
  const [signalFreq, setSignalFreq] = useState(12);    // Hz
  const [sampleRate, setSampleRate] = useState(20);     // Hz
  const [duration] = useState(1.0);                     // seconds

  const nyquistFreq = sampleRate / 2;
  const isAliased = signalFreq > nyquistFreq;

  // Folding a sine about Nyquist reverses its phase. Discarding the sign
  // would put the dashed trace on the opposite side of the sample points.
  const folded = signalFreq - Math.round(signalFreq / sampleRate) * sampleRate;
  const zeroSamples = folded === 0 || Math.abs(folded) === nyquistFreq;
  const apparentFreq = Math.abs(folded);

  const data = useMemo(() => {
    // True continuous signal (dense samples for smooth curve)
    const nContinuous = 1000;
    const tCont: number[] = [];
    const yCont: number[] = [];
    for (let i = 0; i < nContinuous; i++) {
      const t = (duration * i) / (nContinuous - 1);
      tCont.push(t);
      yCont.push(Math.sin(2 * Math.PI * signalFreq * t));
    }

    // Sampled points
    const nSamples = Math.floor(sampleRate * duration);
    const tSamp: number[] = [];
    const ySamp: number[] = [];
    for (let i = 0; i <= nSamples; i++) {
      const t = i / sampleRate;
      if (t > duration) break;
      tSamp.push(t);
      ySamp.push(zeroSamples ? 0 : Math.sin(2 * Math.PI * signalFreq * t));
    }

    // A baseband sinusoid consistent with the samples.
    const tRecon: number[] = [];
    const yRecon: number[] = [];
    for (let i = 0; i < nContinuous; i++) {
      const t = (duration * i) / (nContinuous - 1);
      tRecon.push(t);
      yRecon.push(zeroSamples ? 0 : Math.sin(2 * Math.PI * folded * t));
    }

    return { tCont, yCont, tSamp, ySamp, tRecon, yRecon };
  }, [signalFreq, sampleRate, duration, folded, zeroSamples]);

  // Two seconds place every selectable half-hertz tone on a DFT bin.
  // Show periodic replicas to make the folding about Nyquist visible.
  const spectrumData = useMemo(() => {
    const n = 2 * sampleRate;
    const samples = Array.from({ length: n }, (_, j) =>
      zeroSamples ? 0 : Math.sin(2 * Math.PI * signalFreq * j / sampleRate)
    );
    const freqs = Array.from({ length: 101 }, (_, k) => k / 2);
    const power = freqs.map((_, k) => {
      let re = 0, im = 0;
      samples.forEach((v, j) => {
        const angle = 2 * Math.PI * k * j / n;
        re += v * Math.cos(angle);
        im -= v * Math.sin(angle);
      });
      return (re * re + im * im) / (n * n);
    });
    return { freqs, power };
  }, [signalFreq, sampleRate, zeroSamples]);

  return (
    <SimulationPanel title="Aliasing and the Nyquist Frequency" caption="The spectrum uses two seconds of samples and repeats every sampling frequency. The vertical line marks the Nyquist frequency.">
      <SimulationConfig>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <div>
            <SimulationLabel>Signal frequency: {signalFreq.toFixed(1)} Hz</SimulationLabel>
            <Slider
              value={[signalFreq]}
              onValueChange={([v]) => setSignalFreq(v)}
              min={1}
              max={40}
              step={0.5}
              className="w-full"
            />
          </div>
          <div>
            <SimulationLabel>Sampling rate: {sampleRate.toFixed(0)} Hz (Nyquist: {nyquistFreq.toFixed(1)} Hz)</SimulationLabel>
            <Slider
              value={[sampleRate]}
              onValueChange={([v]) => setSampleRate(v)}
              min={4}
              max={80}
              step={1}
              className="w-full"
            />
          </div>
        </div>

        {zeroSamples ? (
          <p>Every sample lands on a zero crossing. These samples cannot distinguish the sine from zero.</p>
        ) : isAliased && (
          <div className="rounded-md border border-red-500/30 bg-red-500/10 p-3 text-sm text-red-400">
            The signal at {signalFreq.toFixed(1)} Hz exceeds the Nyquist frequency of{' '}
            {nyquistFreq.toFixed(1)} Hz. The apparent frequency is {apparentFreq.toFixed(1)} Hz.
          </div>
        )}
      </SimulationConfig>

      <SimulationMain>
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          <CanvasChart
            data={[
              {
                x: data.tCont,
                y: data.yCont,
                type: 'scatter',
                mode: 'lines',
                line: { color: '#3b82f6', width: 1.5 },
                name: `True signal (${signalFreq} Hz)`,
              },
              ...(isAliased || zeroSamples
                ? [
                    {
                      x: data.tRecon,
                      y: data.yRecon,
                      type: 'scatter' as const,
                      mode: 'lines' as const,
                      line: { color: '#ef4444', width: 2, dash: 'dash' as const },
                      name: zeroSamples ? 'Zero samples' : `Aliased (${apparentFreq.toFixed(1)} Hz)`,
                    },
                  ]
                : []),
              {
                x: data.tSamp,
                y: data.ySamp,
                type: 'scatter',
                mode: 'markers',
                marker: { color: '#10b981', size: 6 },
                name: `Samples (${sampleRate} Hz)`,
              },
            ]}
            layout={{
              title: { text: 'Time Domain' },
              xaxis: { title: { text: 'Time (s)' } },
              yaxis: { title: { text: 'Amplitude' }, range: [-1.3, 1.3] },
              showlegend: true,
              margin: { t: 40, r: 20, b: 50, l: 50 },
            }}
            style={{ width: '100%', height: 380 }}
          />

          <CanvasChart
            data={[
              {
                x: spectrumData.freqs,
                y: spectrumData.power,
                type: 'scatter',
                mode: 'lines',
                line: { color: '#f59e0b', width: 2 },
                fill: 'tozeroy',
                fillcolor: 'rgba(245,158,11,0.15)',
                name: 'Periodic spectrum',
              },
            ]}
            layout={{
              title: { text: 'Sampled spectrum' },
              xaxis: { title: { text: 'Frequency (Hz)' } },
              yaxis: { title: { text: '|DFT / N|²' }, range: [0, 0.3] },
              shapes: [
                {
                  type: 'line',
                  x0: nyquistFreq,
                  x1: nyquistFreq,
                  y0: 'min',
                  y1: 'max',
                  line: { color: '#ef4444', width: 2, dash: 'dash' },
                },
              ],
              showlegend: true,
              margin: { t: 40, r: 20, b: 50, l: 50 },
            }}
            style={{ width: '100%', height: 380 }}
          />
        </div>
      </SimulationMain>

      <SimulationResults>
        <div className="grid grid-cols-3 gap-3">
          <div className="rounded-md border border-[var(--border)] bg-[var(--surface-2)]/50 p-2.5 text-center">
            <div className="text-xs text-[var(--text-muted)]">Signal</div>
            <div className="text-sm font-mono font-semibold text-[var(--text-strong)]">
              {signalFreq.toFixed(1)} Hz
            </div>
          </div>
          <div className="rounded-md border border-[var(--border)] bg-[var(--surface-2)]/50 p-2.5 text-center">
            <div className="text-xs text-[var(--text-muted)]">Nyquist</div>
            <div className="text-sm font-mono font-semibold text-[var(--text-strong)]">
              {nyquistFreq.toFixed(1)} Hz
            </div>
          </div>
          <div className={`rounded-md border p-2.5 text-center ${isAliased ? 'border-red-500/50 bg-red-500/10' : 'border-[var(--border)] bg-[var(--surface-2)]/50'}`}>
            <div className="text-xs text-[var(--text-muted)]">Apparent</div>
            <div className={`text-sm font-mono font-semibold ${isAliased ? 'text-red-400' : 'text-[var(--accent)]'}`}>
              {zeroSamples ? 'Undetermined' : `${apparentFreq.toFixed(1)} Hz`}
            </div>
          </div>
        </div>
      </SimulationResults>
    </SimulationPanel>
  );
}
