import katex from "katex";
import { markdownToHtml } from "@/lib/markdown-to-html";
import { LessonEmbed } from "./LessonEmbed";

export function MarkdownContent({ content }: { content: string }) {
  const { html, placeholders } = markdownToHtml(content, katex);
  const parts = html.split(/%%PLACEHOLDER_(\d+)%%/);
  return (
    <div className="markdown-content">
      {parts.map((part, index) => {
        if (index % 2 === 0) {
          return <div key={index} className="lesson-prose" dangerouslySetInnerHTML={{ __html: part }} />;
        }
        const embed = placeholders[Number(part)];
        return embed && <div key={index} className="my-7"><LessonEmbed type={embed.type} id={embed.id} /></div>;
      })}
    </div>
  );
}
