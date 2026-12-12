# Simulations Guide

## Purpose

Explain how simulation placeholders map to actual React components and how to add new simulations safely.

## Runtime Pieces

| File | Role |
|---|---|
| `src/components/content/MarkdownContent.tsx` | Placeholder extraction and React rendering |
| `src/features/simulation/SimulationHost.tsx` | Viewport-aware lazy loading with fallback |
| `src/features/simulation/simulation-manifest.ts` | Manifest-based id resolution across registries |
| `src/components/visualization/*Simulations.tsx` | Per-topic simulation registries (11 total) |

## Simulation Registries (11 groups)

| Registry file | Topic | Registered IDs |
|---|---|---:|
| `AppliedStatsSimulations.tsx` | `applied-statistics` | 25 |
| `ComplexPhysicsSimulations.tsx` | `complex-physics` | 20 |
| `ContinuumMechanicsSimulations.tsx` | `continuum-mechanics` | 20 |
| `InverseProblemsSimulations.tsx` | `inverse-problems` | 16 |
| `QuantumOpticsSimulations.tsx` | `quantum-optics` | 10 |
| `DynamicalModelsSimulations.tsx` | `dynamical-models` | 20 |
| `AdvancedDeepLearningSimulations.tsx` | `advanced-deep-learning` | 18 |
| `AppliedMachineLearningSimulations.tsx` | `applied-machine-learning` | 17 |
| `ScientificComputingSimulations.tsx` | `scientific-computing` | 15 |
| `OnlineReinforcementSimulations.tsx` | `online-reinforcement-learning` | 21 |
| `EigenvalueSimulations.tsx` | `scientific-computing` | 10 |

Each registry exports:
- `<TOPIC>_SIMULATIONS`: `Record<string, ComponentType<SimulationComponentProps>>` — the id-to-component map
- `<TOPIC>_DESCRIPTIONS`: `Record<string, string>` — human-readable descriptions (used in PDF export)
- `<TOPIC>_FIGURES` (some topics): `Record<string, { src, caption }>` — figure metadata

## Placeholder Contract

Lesson markdown uses:

```md
[[simulation simulation-id]]
```

This `simulation-id` must exist as a key in one topic registry object.

## Add A New Simulation

1. Create component in the appropriate `src/components/visualization/<topic>/` directory.
2. Register id in the topic `*Simulations.tsx` export map: `'simulation-id': SimulationComponent`
3. Add a caption to the topic’s `*_DESCRIPTIONS` object in `src/lib/simulation-descriptions.ts`. Registries re-export these objects.
4. Ensure topic registry module is included in `registryGroups` in `simulation-manifest.ts`.
5. Reference placeholder in markdown lesson: `[[simulation simulation-id]]`
6. Run: `npm run check:simulations` and `npm test`

## Charting Components

Simulations use pure-canvas chart components (not Plotly):

- `src/components/ui/canvas-chart.tsx` — 2D charts (scatter, line, bar, histogram)
- `src/components/ui/canvas-heatmap.tsx` — heatmaps with colorbar
- Both import shared theme from `src/lib/canvas-theme.ts`

Chart types: `ChartTrace` (with `type: 'scatter' | 'histogram' | 'bar'`), `ChartLayout`, `HeatmapData`, `HeatmapLayout`.

## Web Workers

The Lotka–Volterra and order processing workers delegate to pure functions in
`src/domain/simulation/`. Import those same functions for synchronous fallbacks.
Use `mulberry32` or `parkMiller` from `src/lib/math.ts` for repeatable samples.
Keep the generator and seed stable when comparing parameter settings.

- `src/workers/simulation/lotka-volterra.worker.ts` — Euler-method ODE solver
- `src/workers/simulation/mdp-simulation.worker.ts` — MDP cost simulation
- `src/workers/simulation/swiss-roll.worker.ts` — t-SNE and UMAP projections

Client wrapper: `src/features/simulation/simulation-worker.client.ts` (LRU cache, 120 entries).

Shared param/result types live in `src/shared/types/simulation.ts`.

## Fallback And Failure Behavior

- If id resolves, host renders the loaded simulation component.
- If id does not resolve, host attempts `InteractiveGraph` fallback.
- If both paths fail, host renders a visible simulation error block.
- Manifest catches per-registry import failures so a single broken registry is isolated.

## Performance Behavior

- Simulations are not eagerly loaded for all placeholders.
- `SimulationHost` uses two intersection observers:
  - 1200px margin: triggers prefetch (background import)
  - 200px margin: triggers load (renders component)
- User intent (mouseenter, focus, click, touchstart) also forces load.
- First render timing emits a `simulation-first-render` browser event for observability.

## Shared visualization standard

The [migration inventory](simulation-migration.md) lists all 192 IDs. Import UI from [simulation-standard.ts](../../src/components/ui/simulation-standard.ts). The host supplies the figure, description and fullscreen button. Each simulation returns **one titled SimulationPanel with one SimulationMain**, including chart-only and 3D views.

| Placement | Use |
|---|---|
| Before the plot | Put actions, playback, toggles, checkboxes and selects in `SimulationSettings`. Put labeled `Slider` parameters in `SimulationConfig`. Use the shared button and toggle components. |
| Plot | Put `SimulationCanvas`, `SimulationSvg`, WebGL or related chart grids in `SimulationMain`. Use `scaleMode="contain"` for fixed aspect ratios. Supply geometry and accessible names. Let [simulations.css](../../src/app/simulations.css) set the frame, spacing and responsive layout. |
| Comparison | Place a secondary chart in `SimulationAux` after the main plot. Wrap the pair in `SimulationComparison` for responsive columns. |
| Below | Use `SimulationLegend` for keyed series, `SimulationResults` for changing values, `SimulationReadout` for individual metrics and `SimulationNote` for explanation. Give changing status messages an accessible live output. |

Use the display typeface for the title, sans serif for explanations and tabular monospace for controls, axes, legends and readouts. Keep input labels visible. Pair color with text, line styles or symbols.

Use `swatch` and `tint` for chart traces, HTML and SVG. [canvas-theme.ts](../../src/lib/canvas-theme.ts) owns the light and dark inks, canvas fonts and data color helpers. Use `useCanvasTheme()` in React and `getCanvasTheme()` when painting pixels. Canvas and Three.js need resolved colors. Use `useCanvasPlot` for high-DPI canvas drawing. Scientific scales may encode intensity, sign, angles or image channels. Keep the same data meaning across themes, including a neutral zero for signed Wigner plots.

Fullscreen keeps the same mounted components and state. Wide displays place controls, readouts and auxiliary plots beside the main plot. Compact screens keep the inline order. Leave fullscreen positioning and slot attributes to the shared components.

```tsx
import {
  CanvasChart, SimulationConfig, SimulationLabel, SimulationMain,
  SimulationPanel, SimulationResults, Slider, swatch,
} from '@/components/ui/simulation-standard';

// Inside the component, after computing the samples and readout
return (
  <SimulationPanel title="Harmonic motion">
    <SimulationConfig>
      <div>
        <SimulationLabel>Frequency · {frequency} Hz</SimulationLabel>
        <Slider min={1} max={10} value={[frequency]} onValueChange={([f]) => setFrequency(f)} />
      </div>
    </SimulationConfig>
    <SimulationMain>
      <CanvasChart
        data={[{ x: time, y: displacement, line: { color: swatch.blue } }]}
        layout={{ xaxis: { title: 'Time (s)' }, yaxis: { title: 'Displacement (m)' } }}
      />
    </SimulationMain>
    <SimulationResults>Period · {(1 / frequency).toFixed(3)} s</SimulationResults>
  </SimulationPanel>
);
```

Run `npm run check:simulations` to check IDs, frame conventions, control placement and hardcoded styling. Run `npm test` to compare the manifest with the registries, render each ID in both themes and exercise chart geometry at two widths. Check interactions and actual pixels in a browser as well.

## 3D Simulations (Three.js / React Three Fiber)

3D simulations use `@react-three/fiber` (R3F) with helpers from `@react-three/drei`. The key libraries:

| Package | Version | Role |
|---|---|---|
| `three` | 0.182 | Core 3D engine |
| `@react-three/fiber` | 9.x | React renderer for Three.js |
| `@react-three/drei` | 10.x | Helpers: `OrbitControls`, `Html`, `Line`, etc. |
| `@react-three/postprocessing` | 3.x | Bloom and other post-processing effects |

### Component structure

The parent owns controls, parameters and a `SimulationMain` with a responsive height. Mount the R3F `Canvas` with `dpr={[1, 2]}` inside it. Only use R3F hooks inside descendants of that canvas. Keep simulation state independent of the current colors.

### Camera and controls

Use `OrbitControls` from drei for interactive drag-to-rotate. Do **not** add manual view-angle sliders — OrbitControls replaces them.

```tsx
<OrbitControls
  enableDamping           // smooth deceleration after drag
  dampingFactor={0.08}
  minDistance={2}          // zoom limits
  maxDistance={12}
  makeDefault             // set as default camera control
/>
```

Optional props: `autoRotate`, `autoRotateSpeed`, `enablePan`, `enableZoom`, `enableRotate`.

### Dark mode and lighting

Read `const theme = useCanvasTheme()` and set `<color attach="background" args={[theme.bg]} />` inside the canvas. Use `theme.colors` for materials, `sceneLight` for neutral light and `useTheme() === 'dark'` to tune intensity or bloom. Update instanced colors when the palette changes.

### Post-processing (Bloom)

Apply bloom in dark mode only for a glowing effect. Wrap in `<EffectComposer>`:

```tsx
import { EffectComposer, Bloom } from '@react-three/postprocessing';

{isDark && (
  <EffectComposer>
    <Bloom
      luminanceThreshold={0.2}
      luminanceSmoothing={0.9}
      intensity={1.4}
      mipmapBlur
    />
  </EffectComposer>
)}
```

Materials that should glow need `toneMapped={false}` and an `emissive` + `emissiveIntensity`.

### Instanced meshes (many identical objects)

For grids, particle systems, or networks with many objects (100+), use `<instancedMesh>` for performance:

```tsx
const dummy = new THREE.Object3D();

function MyGrid({ data }: { data: number[][] }) {
  const meshRef = useRef<THREE.InstancedMesh>(null);
  const count = data.length * data[0].length;

  useEffect(() => {
    const mesh = meshRef.current;
    if (!mesh) return;
    for (let i = 0; i < count; i++) {
      dummy.position.set(x, y, z);
      dummy.updateMatrix();
      mesh.setMatrixAt(i, dummy.matrix);
    }
    mesh.instanceMatrix.needsUpdate = true;
  }, [data]);

  return (
    <instancedMesh ref={meshRef} args={[undefined, undefined, count]}>
      <boxGeometry args={[0.9, 0.5, 0.9]} />
      <meshStandardMaterial vertexColors />
    </instancedMesh>
  );
}
```

### Labels in 3D

Use `<Html>` from drei for text labels that stay screen-aligned and readable at any angle:

```tsx
import { Html } from '@react-three/drei';

<Html position={[x, y, z]} center style={{ pointerEvents: 'none' }}>
  <span className="font-mono text-sm" style={{ color: swatch.red }}>
    Label
  </span>
</Html>
```

### Lines and arrows

Use `<Line>` from drei for lines with controllable width (native WebGL lines are always 1px):

```tsx
import { Line } from '@react-three/drei';

<Line
  points={[[0,0,0], [1,1,1]]}
  color={theme.colors.purple}
  lineWidth={2.5}
  dashed              // optional
  dashSize={0.12}
  gapSize={0.06}
/>
```

For arrows, combine a `<Line>` shaft with a `<coneGeometry>` arrowhead, aligned via quaternion:

```tsx
const dir = new THREE.Vector3().subVectors(toV, fromV).normalize();
const quaternion = new THREE.Quaternion().setFromUnitVectors(
  new THREE.Vector3(0, 1, 0), dir
);

<mesh position={conePosition} quaternion={quaternion}>
  <coneGeometry args={[radius, height, 8]} />
  <meshBasicMaterial color={color} />
</mesh>
```

### Animation (useFrame)

For continuous animation or physics updates, use the `useFrame` hook inside a Scene component:

```tsx
import { useFrame } from '@react-three/fiber';

useFrame((state, delta) => {
  groupRef.current.rotation.y += delta * 0.05;
});
```

### Existing 3D simulations (reference examples)

| Component | Pattern | Key technique |
|---|---|---|
| `LorenzAttractor` | Tube geometry + vertex colors | `TubeGeometry`, `CatmullRomCurve3`, velocity-based coloring |
| `IsingModel` | Instanced grid | `<instancedMesh>`, per-instance color via `InstancedBufferAttribute` |
| `SandpileModel` | Animated height field | `useFrame` animation loop, instanced cubes |
| `ScaleFreeNetwork` | Node-link 3D graph | `useFrame` for slow rotation, instanced spheres + line geometry |
| `GeometricProjection` | Vector arrows + plane | `<Line>` + cone arrowheads, `<Html>` labels, custom quad geometry |

## Browser review

Run `npm run test:e2e` with Chromium installed. The topic checks load each featured
experiment and one embedded experiment per subject at 375 and 1440 pixels, change
themes and check the page and figure bounds. The same run covers the cover page,
topic list and map, gallery, lesson introduction and selected controls in both layouts.
Set `CAPTURE_TOPIC_SCREENSHOTS=1` to save images under `test-results/`. Inspect the
images for clipped labels, low contrast and obscured controls. On pushes to main,
CI runs against the production build and retains the images for one day.

## Checking numerical changes

Keep numerical kernels independent of React in `src/domain/simulation/`. Test a known
limit or conserved quantity alongside representative inputs. For example, QR iteration
preserves the trace and the infinite Ising chain has zero magnetization at zero field
for finite positive temperature. Distinguish model parameters from measured quantities
in the controls and legends. The error-versus-step experiment changes its error model
while the browser keeps the same arithmetic.

Use the shared kernels in `src/domain/simulation/` when a comparison and a standalone
experiment use the same physics. The bar examples share `solveBar`, the stress plots
share `stressStrainCurve` and both number-state plots share `fockWigner`. For a sweep
of regularization strengths, call `prepareTikhonov` once for a fixed matrix and data
vector, then reuse the returned solver for each positive strength.
