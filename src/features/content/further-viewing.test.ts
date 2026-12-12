import { describe, expect, it } from 'vitest';
import { TOPIC_ROUTES } from '@/lib/topic-navigation';
import { FURTHER_VIEWING } from './further-viewing';

describe('Further Viewing', () => {
  it.each(TOPIC_ROUTES)('lists 3–5 distinct video references for $topicId', ({ topicId }) => {
    const videos = FURTHER_VIEWING[topicId];
    expect(videos.length).toBeGreaterThanOrEqual(3);
    expect(videos.length).toBeLessThanOrEqual(5);
    expect(new Set(videos.map(({ url }) => url)).size).toBe(videos.length);

    for (const { url, title, channel, note } of videos) {
      expect(url).toMatch(/^https:\/\/www\.youtube\.com\/watch\?v=[a-zA-Z0-9_-]{11}$/);
      for (const text of [title, channel, note]) expect(text.trim()).not.toBe('');
    }
  });
});
