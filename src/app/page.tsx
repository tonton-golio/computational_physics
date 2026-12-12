import Link from 'next/link';
import { TOPIC_ROUTES } from '@/lib/topic-navigation';
import { getOrderedLessonSlugs, isLandingPage } from '@/features/content/topic-lessons';
import { FeaturedSimulations } from '@/components/landing/FeaturedSimulations';
import { LorenzPlate } from '@/components/landing/LorenzPlate';
import { Mark } from '@/components/layout/Brand';

export default function HomePage() {
  const count = TOPIC_ROUTES.reduce(
    (total, { topicId }) =>
      total + getOrderedLessonSlugs(topicId).filter((slug) => !isLandingPage(slug)).length,
    0
  );

  return (
    <>
      <section className="cover">
        <div className="page-shell home-hero">
          <div>
            <p className="machine byline">
              Anton Golles <span>/</span> {TOPIC_ROUTES.length} topics <span>/</span> {count}{' '}
              lessons
            </p>
            <h1 className="display-title">
              <span>Computational</span>
              <span>
                physics <Mark />
              </span>
            </h1>
            <p className="hero-description">
              Interactive models and notes from my master’s in Computational Physics at the Niels
              Bohr Institute, University of Copenhagen.
            </p>
            <div className="hero-links">
              <Link className="primary-link" href="/topics">
                Browse topics <span aria-hidden="true">→</span>
              </Link>
              <Link className="reading-link" href="/simulations">
                All simulations <span aria-hidden="true">↗</span>
              </Link>
            </div>
          </div>
          <LorenzPlate />
        </div>
      </section>
      <div className="page-shell">
        <FeaturedSimulations />
      </div>
    </>
  );
}
