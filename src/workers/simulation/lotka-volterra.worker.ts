import { solveLotkaVolterra } from '@/domain/simulation/lotka-volterra';
import type { LotkaVolterraParams } from '@/shared/types/simulation';

self.onmessage = (event: MessageEvent<LotkaVolterraParams>) => {
  self.postMessage(solveLotkaVolterra(event.data));
};
