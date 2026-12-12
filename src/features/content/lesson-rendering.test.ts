import katex from 'katex';
import { describe, expect, it } from 'vitest';
import { listLessonSlugs, readLessonDocument } from '@/infra/content/file-content-repository';
import { markdownToHtml } from '@/lib/markdown-to-html';
import { TOPICS } from '@/lib/topic-config';

describe('published lessons', () => {
  for (const topic of Object.keys(TOPICS)) {
    const slugs = listLessonSlugs(topic);
    it.each(slugs)(topic + '/%s renders math, embeds and lesson links', (slug) => {
      const lesson = readLessonDocument(topic, slug);
      if (!lesson) throw new Error('Missing lesson');
      const { html, placeholders } = markdownToHtml(lesson.content, katex);
      expect(
        html.match(/class="katex-error"[^>]*|%%MATH_\d+%%|\[\[simulation [^\]]+\]\]/g)
      ).toBeNull();

      // Resolve markers in document order, just as MarkdownContent does.
      const figures = Array.from(html.matchAll(/%%PLACEHOLDER_(\d+)%%/g), (match) => {
        return placeholders[Number(match[1])];
      });
      expect(figures.filter((p) => p.type === 'simulation').map((p) => p.id)).toEqual(
        Array.from(lesson.content.matchAll(/\[\[simulation ([^\]]+)\]\]/g), (m) => m[1].trim())
      );
      for (const [, target] of html.matchAll(/href="\.\/([^"?#]+)[^"]*"/g)) {
        expect(slugs).toContain(target);
      }
    });
  }
});
