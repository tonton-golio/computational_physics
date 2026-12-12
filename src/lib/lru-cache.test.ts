import { expect, it } from 'vitest';
import { LruCache } from './lru-cache';

it('refreshes reads and replacements before evicting the oldest result', () => {
  const cache = new LruCache<number>(2);
  cache.set('a', 0);
  cache.set('b', 1);
  expect(cache.get('a')).toBe(0);
  cache.set('c', 2);
  expect(cache.get('b')).toBeUndefined();
  cache.set('a', 3);
  cache.set('d', 4);
  expect(cache.get('c')).toBeUndefined();
  expect(cache.get('a')).toBe(3);
  expect(cache.get('d')).toBe(4);
});
