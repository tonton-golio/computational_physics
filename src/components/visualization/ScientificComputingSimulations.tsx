"use client";

import React from 'react';
import LeastSquaresDemo from './scientific-computing/LeastSquaresDemo';
import ReactionDiffusion from './scientific-computing/ReactionDiffusion';
import LUDecomposition from './scientific-computing/LUDecomposition';
import ConditionNumberDemo from './scientific-computing/ConditionNumberDemo';
import GaussianElimDemo from './scientific-computing/GaussianElimDemo';
import Himmelblau2D from './nonlinear-equations/Himmelblau2D';
import Newton1D from './nonlinear-equations/Newton1D';
import ErrorVsH from './scientific-computing/ErrorVsH';
import GeometricProjection from './scientific-computing/GeometricProjection';
import BasinsOfAttraction from './scientific-computing/BasinsOfAttraction';
import RosenbrockBanana from './scientific-computing/RosenbrockBanana';
import AliasingSlider from './scientific-computing/AliasingSlider';
import StabilityRegions from './scientific-computing/StabilityRegions';
import HeatEquation2D from './scientific-computing/HeatEquation2D';
import type { SimulationComponentProps } from '@/shared/types/simulation';


export const SCIENTIFIC_COMPUTING_SIMULATIONS: Record<string, React.ComponentType<SimulationComponentProps>> = {
  'least-squares-demo': LeastSquaresDemo,
  'reaction-diffusion': ReactionDiffusion,
  'lu-decomposition': LUDecomposition,
  'lu-decomp-demo': LUDecomposition,
  'condition-number-demo': ConditionNumberDemo,
  'gaussian-elim-demo': GaussianElimDemo,
  'himmelblau-2d': Himmelblau2D,
  'newton-1d': Newton1D,
  'error-vs-h': ErrorVsH,
  'geometric-projection': GeometricProjection,
  'basins-of-attraction': BasinsOfAttraction,
  'rosenbrock-banana': RosenbrockBanana,
  'aliasing-slider': AliasingSlider,
  'stability-regions': StabilityRegions,
  'heat-equation-2d': HeatEquation2D,
};

// ============ CO-LOCATED DESCRIPTIONS ============

export { SCI_DESCRIPTIONS } from "@/lib/simulation-descriptions";
