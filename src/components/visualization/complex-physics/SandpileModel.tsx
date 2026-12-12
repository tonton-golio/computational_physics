"use client";

import React, { useRef, useState, useEffect, useCallback, useMemo } from 'react';
import { mulberry32, clamp } from '@/lib/math';
import { Canvas, useFrame } from '@react-three/fiber';
import { OrbitControls } from '@react-three/drei';
import { EffectComposer, Bloom } from '@react-three/postprocessing';
import * as THREE from 'three';
import { Slider } from '@/components/ui/slider';
import { CanvasChart } from '@/components/ui/canvas-chart';
import { SimulationMain } from '@/components/ui/simulation-main';
import { SimulationPanel, SimulationSettings, SimulationConfig, SimulationResults, SimulationAux, SimulationLabel, SimulationPlayButton, SimulationButton } from '@/components/ui/simulation-panel';
import type { SimulationComponentProps } from '@/shared/types/simulation';
import { useTheme, type Theme } from '@/lib/use-theme';

/* ------------------------------------------------------------------ */
/*  Topple logic                                                       */
/* ------------------------------------------------------------------ */

function topple(grid: number[][], i: number, j: number, size: number): number {
  let count = 0;
  const stack: [number, number][] = [[i, j]];
  while (stack.length > 0) {
    const [x, y] = stack.pop()!;
    while (grid[x][y] >= 4) {
      grid[x][y] -= 4;
      count++;
      if (x > 0) {
        grid[x - 1][y] += 1;
        if (grid[x - 1][y] >= 4) stack.push([x - 1, y]);
      }
      if (x < size - 1) {
        grid[x + 1][y] += 1;
        if (grid[x + 1][y] >= 4) stack.push([x + 1, y]);
      }
      if (y > 0) {
        grid[x][y - 1] += 1;
        if (grid[x][y - 1] >= 4) stack.push([x, y - 1]);
      }
      if (y < size - 1) {
        grid[x][y + 1] += 1;
        if (grid[x][y + 1] >= 4) stack.push([x, y + 1]);
      }
    }
  }
  return count;
}

/* ------------------------------------------------------------------ */
/*  Turbo-like color palette                                           */
/* ------------------------------------------------------------------ */

function turboColor(t: number): [number, number, number] {
  const r = clamp(
    0.13572138 + t * (4.6153926 + t * (-42.66032258 + t * (132.13108234 + t * (-152.94239396 + t * 59.28637943)))), 0, 1);
  const g = clamp(
    0.09140261 + t * (2.19418839 + t * (4.84296658 + t * (-14.18503333 + t * 7.56348409))), 0, 1);
  const b = clamp(
    0.10667330 + t * (12.64194608 + t * (-60.58204836 + t * (110.36276771 + t * (-89.90310912 + t * 27.34824973)))), 0, 1);
  return [r, g, b];
}

/* ------------------------------------------------------------------ */
/*  Simulation state                                                   */
/* ------------------------------------------------------------------ */

interface SimState {
  grid: number[][];
  rng: () => number;
  step: number;
  avalanches: number[];
  avalancheCount: number;
}

function createSimState(size: number, seed: number): SimState {
  const rng = mulberry32((size * 97 + seed * 131) >>> 0);
  return {
    grid: Array.from({ length: size }, () => Array.from({ length: size }, () => 1 + Math.floor(rng() * 3))),
    rng,
    step: 0,
    avalanches: [],
    avalancheCount: 0,
  };
}

function addGrains(sim: SimState, count: number) {
  const size = sim.grid.length;
  for (let n = 0; n < count; n++) {
    const row = Math.floor(sim.rng() * size);
    const col = Math.floor(sim.rng() * size);
    sim.grid[row][col]++;
    const topplings = topple(sim.grid, row, col, size);
    if (topplings) {
      sim.avalanches.push(topplings);
      sim.avalancheCount++;
    }
    sim.step++;
  }
}

const grainColors = ['#152e32', '#376b6c', '#9ec5a7', '#f4c27e'];

function SandpileMap({ sim, playing, speed, onStep }: {
  sim: SimState; playing: boolean; speed: number;
  onStep: (step: number, avalanches: number) => void;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const ctx = ref.current?.getContext('2d');
    if (!ctx) return;
    let frame = 0;
    function draw() {
      if (playing) addGrains(sim, speed);
      sim.grid.forEach((row, y) => row.forEach((height, x) => {
        ctx!.fillStyle = grainColors[height];
        ctx!.fillRect(x, y, 1, 1);
      }));
      onStep(sim.step, sim.avalancheCount);
      if (playing) frame = requestAnimationFrame(draw);
    }
    draw();
    return () => cancelAnimationFrame(frame);
  }, [sim, playing, speed, onStep]);
  return (
    <canvas ref={ref} width={sim.grid.length} height={sim.grid.length}
      className="mx-auto block h-full max-w-full object-contain" style={{ imageRendering: 'pixelated', aspectRatio: '1' }}
      aria-label="Sandpile viewed from above, colored by number of grains per site" role="img" />
  );
}

/* ------------------------------------------------------------------ */
/*  Animated 3D Instanced Grid (renders inside Canvas)                 */
/* ------------------------------------------------------------------ */

function AnimatedSandpileGrid({
  simRef,
  size,
  speed,
  playing,
  onStep,
}: {
  simRef: React.MutableRefObject<SimState>;
  size: number;
  speed: number;
  playing: boolean;
  onStep: (step: number, avalancheCount: number) => void;
}) {
  const meshRef = useRef<THREE.InstancedMesh>(null!);
  const dummy = useMemo(() => new THREE.Object3D(), []);
  const colorObj = useMemo(() => new THREE.Color(), []);
  const frameCount = useRef(0);

  // Use refs for values read inside useFrame to avoid stale closures
  const playingRef = useRef(playing);
  const speedRef = useRef(speed);
  useEffect(() => {
    playingRef.current = playing;
    speedRef.current = speed;
  }, [playing, speed]);

  const totalCells = size * size;
  const heightScale = 0.6;
  const baseHeight = 0.08;
  const cellSize = 0.9;

  const updateMesh = useCallback(() => {
    const mesh = meshRef.current;
    if (!mesh) return;
    const sim = simRef.current;
    const offset = (size - 1) / 2;

    let idx = 0;
    for (let i = 0; i < size; i++) {
      for (let j = 0; j < size; j++) {
        const val = sim.grid[i][j];
        const h = baseHeight + val * heightScale;

        dummy.position.set(
          (j - offset) * cellSize,
          h / 2,
          (i - offset) * cellSize,
        );
        dummy.scale.set(cellSize * 0.92, h, cellSize * 0.92);
        dummy.updateMatrix();
        mesh.setMatrixAt(idx, dummy.matrix);

        const t = Math.min(val / 3, 1);
        const [r, g, b] = turboColor(t);
        colorObj.setRGB(r, g, b);
        mesh.setColorAt(idx, colorObj);

        idx++;
      }
    }

    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
  }, [simRef, size, dummy, colorObj, baseHeight, heightScale, cellSize]);

  useFrame(() => {
    if (!playingRef.current) return;
    const sim = simRef.current;
    const spd = speedRef.current;

    addGrains(sim, spd);

    updateMesh();

    // Throttle React state updates to every 3 frames
    frameCount.current++;
    if (frameCount.current % 3 === 0) {
      onStep(sim.step, sim.avalancheCount);
    }
  });

  // Draw the stable starting configuration before the first grain falls.
  useEffect(() => {
    updateMesh();
  }, [updateMesh]);

  return (
    <instancedMesh ref={meshRef} args={[undefined, undefined, totalCells]}>
      <boxGeometry args={[1, 1, 1]} />
      <meshStandardMaterial
        roughness={0.45}
        metalness={0.15}
        toneMapped={false}
      />
    </instancedMesh>
  );
}

/* ------------------------------------------------------------------ */
/*  Dark ground plane beneath the grid                                 */
/* ------------------------------------------------------------------ */

function GroundPlane({ size, theme }: { size: number; theme: Theme }) {
  const extent = size * 0.95;
  return (
    <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, -0.01, 0]} receiveShadow>
      <planeGeometry args={[extent, extent]} />
      <meshStandardMaterial
        color={theme === 'light' ? '#dfe8fb' : '#111118'}
        roughness={0.9}
        metalness={0.0}
      />
    </mesh>
  );
}

/* ------------------------------------------------------------------ */
/*  Main exported component                                            */
/* ------------------------------------------------------------------ */

export default function SandpileModel({}: SimulationComponentProps) {
  const theme = useTheme();
  const isDark = theme === 'dark';
  const [view3D, setView3D] = useState(false);
  const [viewMessage, setViewMessage] = useState('');
  const [size, setSize] = useState(25);
  const [speed, setSpeed] = useState(5);
  const [playing, setPlaying] = useState(false);
  const [stepCount, setStepCount] = useState(0);
  const [avalancheCount, setAvalancheCount] = useState(0);
  const [rerun, setRerun] = useState(0);
  const simRef = useMemo(() => ({ current: createSimState(size, rerun) }), [size, rerun]);

  // Reset simulation when size or rerun changes
  useEffect(() => {

    setStepCount(0);
    setAvalancheCount(0);
  }, [size, rerun]);

  const handleStep = useCallback((step: number, avCount: number) => {
    setStepCount(step);
    setAvalancheCount(avCount);
  }, []);

  // Snapshot avalanche data for chart — recompute every 200 steps or when paused
  const chartEpoch = playing ? Math.floor(stepCount / 200) : stepCount;
  const chartAvalanches = useMemo(() => {
    return simRef.current.avalanches.filter(v => v > 0);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [chartEpoch, playing, simRef]);

  const camDist = size * 1.52;

  return (
    <SimulationPanel title="Abelian Sandpile Model">
      <SimulationSettings>
        <SimulationPlayButton isRunning={playing} onToggle={() => setPlaying(p => !p)} />
        <SimulationButton variant="secondary" onClick={() => setRerun(v => v + 1)}>
          Reset
        </SimulationButton>
        <SimulationButton aria-pressed={view3D} onClick={() => {
          if (!view3D) {
            const gl = document.createElement('canvas').getContext('webgl2');
            if (!gl) {
              setViewMessage('The 3D view requires WebGL 2. The map shows the same pile.');
              return;
            }
            gl.getExtension('WEBGL_lose_context')?.loseContext();
          }
          setViewMessage('');
          setView3D(!view3D);
        }}>3D view</SimulationButton>
        {viewMessage && <span role="status" className="text-sm">{viewMessage}</span>}
      </SimulationSettings>
      <SimulationConfig>
        <div>
          <SimulationLabel>Grid Size: {size}</SimulationLabel>
          <Slider aria-label="Grid side length" value={[size]} onValueChange={([v]) => setSize(v)} min={15} max={80} step={5} className="w-48" />
        </div>
        <div>
          <SimulationLabel>Speed: {speed} grains/frame</SimulationLabel>
          <Slider aria-label="Grains added per frame" value={[speed]} onValueChange={([v]) => setSpeed(v)} min={1} max={50} step={1} className="w-48" />
        </div>
      </SimulationConfig>

      {/* 3D Height-Field Visualization */}
      <SimulationMain
        className="w-full rounded-lg overflow-hidden"
        style={{ height: 'clamp(250px, 38vw, 420px)', background: isDark ? '#08080c' : '#f0f4ff' }}
      >
        {view3D ? <Canvas
          key={`${size}-${rerun}-${theme}`}
          camera={{
            position: [camDist * 0.7, camDist * 0.55, camDist * 0.7],
            fov: 50,
            near: 0.1,
            far: camDist * 5,
          }}
          gl={{ antialias: true, toneMapping: THREE.ACESFilmicToneMapping, toneMappingExposure: isDark ? 1.2 : 1.0 }}
        >
          <color attach="background" args={[isDark ? '#08080c' : '#f0f4ff']} />
          <ambientLight intensity={isDark ? 0.35 : 0.6} />
          <directionalLight
            position={[camDist * 0.8, camDist * 1.2, camDist * 0.4]}
            intensity={isDark ? 1.1 : 1.4}
          />
          <directionalLight
            position={[-camDist * 0.5, camDist * 0.6, -camDist * 0.7]}
            intensity={isDark ? 0.4 : 0.6}
            color={isDark ? '#6688cc' : '#aabbee'}
          />

          <GroundPlane size={size} theme={theme} />
          <AnimatedSandpileGrid
            simRef={simRef}
            size={size}
            speed={speed}
            playing={playing}
            onStep={handleStep}
          />

          <OrbitControls
            target={[0, 0.5, 0]}
            enablePan
            enableZoom
            minDistance={size * 0.3}
            maxDistance={size * 2.5}
          />

          {isDark && (
            <EffectComposer>
              <Bloom
                intensity={0.3}
                luminanceThreshold={0.6}
                luminanceSmoothing={0.4}
                mipmapBlur
              />
            </EffectComposer>
          )}
        </Canvas> : <SandpileMap sim={simRef.current} playing={playing} speed={speed} onStep={handleStep} />}
      </SimulationMain>
      <SimulationResults>
        {!view3D && <div className="flex flex-wrap gap-3 text-xs" aria-label="Map legend">
          {grainColors.map((color, height) => <span key={color} className="inline-flex items-center gap-1">
            <span className="size-3 rounded-sm border border-[var(--border-strong)]" style={{ backgroundColor: color }} />{height} {height === 1 ? 'grain' : 'grains'}
          </span>)}
        </div>}
        <div className="text-sm text-[var(--text-muted)]">
          Grains added: {stepCount.toLocaleString()} · Avalanches: {avalancheCount.toLocaleString()}
        </div>
      </SimulationResults>

      {/* Avalanche Histogram */}
      {chartAvalanches.length > 0 && (
        <SimulationAux>
          <CanvasChart
            data={[
              {
                x: chartAvalanches,
                type: 'histogram',
                marker: { color: '#f59e0b' },
                nbinsx: 50,
              },
            ]}
            layout={{
              title: { text: 'Avalanche Size Distribution' },
              xaxis: { title: { text: 'Avalanche size' }, type: 'log' },
              yaxis: { title: { text: 'Count' }, type: 'log' },
              margin: { t: 40, r: 20, b: 50, l: 60 },
            }}
            style={{ width: '100%', height: 360 }}
          />
        </SimulationAux>
      )}
    </SimulationPanel>
  );
}
