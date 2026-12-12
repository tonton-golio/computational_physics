'use client';

// Public entry point for registered simulations. SimulationHost owns the
// outer figure, caption and fullscreen button. A simulation owns one panel.
export {
  SimulationPanel,
  SimulationComparison,
  SimulationSettings,
  SimulationConfig,
  SimulationAux,
  SimulationResults,
  SimulationReadout,
  SimulationNote,
  SimulationLabel,
  SimulationToggle,
  SimulationButton,
  SimulationPlayButton,
  SimulationCheckbox,
  SimulationLegend,
} from './simulation-panel';
export { SimulationMain, SimulationCanvas, SimulationSvg } from './simulation-main';
export { Slider } from './slider';
export { CanvasChart, type ChartTrace, type ChartLayout } from './canvas-chart';
export { CanvasHeatmap, type HeatmapData, type HeatmapLayout } from './canvas-heatmap';
export { swatch, tint } from '@/lib/canvas-theme';
