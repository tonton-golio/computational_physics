import Link from 'next/link';
import { TOPICS, type TopicId } from '@/lib/topic-config';
import { chapterNumber, topicHref, topicSections } from '@/lib/topic-navigation';

export default function HomePage() {
  return (
    <section className="page-shell cover" data-version="V02.01.009">
      <div className="cover-heading">
        <h1 className="page-title">Computational physics</h1>
        <Link className="primary-link" href="/simulations">
          All simulations <span aria-hidden="true">→</span>
        </Link>
      </div>
      <nav aria-label="Subjects">
        <Link className="reading-link machine" href="/topics">
          Browse topics <span aria-hidden="true">↗</span>
        </Link>
        <ol className="cover-index">
          {topicSections.flatMap(({ topics }) =>
            topics.map((id) => (
              <li key={id}>
                <Link href={topicHref(id)}>
                  <span className="machine chapter" aria-hidden="true">
                    {String(chapterNumber(id)).padStart(2, '0')}
                  </span>
                  {TOPICS[id as TopicId].title}
                </Link>
              </li>
            ))
          )}
        </ol>
      </nav>
    </section>
  );
}
