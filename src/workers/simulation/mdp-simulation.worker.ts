import { runMDPSimulation } from '@/domain/simulation/mdp-simulation';
import type { MDPSimulationParams } from '@/shared/types/simulation';

self.onmessage = (event: MessageEvent<MDPSimulationParams>) => {
  self.postMessage(runMDPSimulation(event.data));
};
