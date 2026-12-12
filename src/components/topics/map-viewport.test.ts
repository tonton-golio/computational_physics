import { expect, it } from 'vitest';
import { initialViewport, zoomAt } from './map-viewport';

it('anchors off-center zoom and reverses the transformation', () => {
  const next = zoomAt(initialViewport, 2, 0.25, 0.75);
  expect(next).toEqual({ zoom: 2, pan: { x: 0.25, y: -0.25 } });
  expect(zoomAt(next, 0.5, 0.25, 0.75)).toEqual(initialViewport);
});

it('bounds zoom and translation even for large gestures', () => {
  const next = zoomAt(initialViewport, 100, 0, 1);
  expect(next).toEqual({ zoom: 4, pan: { x: 1.5, y: -1.5 } });
  expect(zoomAt(next, 0.001).zoom).toBe(0.8);
});
