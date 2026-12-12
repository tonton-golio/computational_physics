import { mulberry32, tsne } from '@/components/visualization/applied-machine-learning/ml-utils';

interface ProjectionRequest {
  data: number[][];
  neighbors: number;
  iterations?: number;
}

self.onmessage = async (event: MessageEvent<ProjectionRequest>) => {
  const { data, neighbors, iterations } = event.data;
  try {
    if (iterations !== undefined) {
      self.postMessage(tsne(data, { perplexity: neighbors, iterations, seed: 42 }));
      return;
    }
    const { UMAP } = await import('umap-js');
    const model = new UMAP({
      nNeighbors: neighbors,
      nComponents: 2,
      minDist: 0.1,
      nEpochs: 200,
      random: mulberry32(42),
    });
    self.postMessage(model.fit(data));
  } catch {
    self.postMessage('error');
  }
};
