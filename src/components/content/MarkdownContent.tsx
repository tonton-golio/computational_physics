import katex from 'katex';
import { markdownToHtml } from '@/lib/markdown-to-html';
import { LessonEmbed } from './LessonEmbed';

export function MarkdownContent({
  content,
  section,
  summary,
}: {
  content: string;
  section: string;
  summary?: string;
}) {
  const { html, placeholders } = markdownToHtml(content, katex);
  const parts = html.split(/%%PLACEHOLDER_(\d+)%%/);
  let figure = 0;
  return (
    <div className="markdown-content">
      {summary && (
        <aside className="margin-note">
          <span className="machine">§ {section}</span>
          {summary}
        </aside>
      )}
      {parts.map((part, index) => {
        if (index % 2 === 0) {
          return (
            <div key={index} className="lesson-prose" dangerouslySetInnerHTML={{ __html: part }} />
          );
        }
        const embed = placeholders[Number(part)];
        const numbered = embed?.type === 'simulation' || embed?.type === 'figure';
        const number = numbered ? `${section}.${++figure}` : undefined;
        return (
          embed && (
            <div key={index} className="my-7">
              <LessonEmbed number={number} type={embed.type} id={embed.id} />
            </div>
          )
        );
      })}
    </div>
  );
}
