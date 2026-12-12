import { clamp } from '@/lib/math';

export const initialViewport = { zoom: 1, pan: { x: 0, y: 0 } };

export function boundedPan(x: number, y: number) {
  return { x: clamp(x, -1.5, 1.5), y: clamp(y, -1.5, 1.5) };
}

/** Keep the same world point at the cursor or the midpoint of a pinch. */
export function zoomAt({ zoom, pan }: typeof initialViewport, factor: number, x = 0.5, y = 0.5) {
  const nextZoom = clamp(zoom * factor, 0.8, 4);
  const ratio = nextZoom / zoom;
  const offset = (center: number, shift: number) => {
    const delta = clamp(center, 0, 1) - 0.5;
    return delta - (delta - shift) * ratio;
  };
  return { zoom: nextZoom, pan: boundedPan(offset(x, pan.x), offset(y, pan.y)) };
}
