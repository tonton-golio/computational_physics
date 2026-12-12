import Link from "next/link";
import { TOPIC_ROUTES } from "@/lib/topic-navigation";
import { getOrderedLessonSlugs, isLandingPage } from "@/features/content/topic-lessons";
import { FeaturedSimulations } from "@/components/landing/FeaturedSimulations";
import { LorenzPlate } from "@/components/landing/LorenzPlate";

export default function HomePage() {
  const count = TOPIC_ROUTES.reduce(
    (total, { topicId }) => total + getOrderedLessonSlugs(topicId).filter((slug) => !isLandingPage(slug)).length,
    0
  );

  return (
    <div className="page-shell">
      <section className="home-hero">
        <div>
          <p className="catalog-meta">
            Anton Golles <span aria-hidden="true">/</span> {TOPIC_ROUTES.length} topics · {count} lessons
          </p>
          <h1 className="display-title">
            Computational
            <br />
            <em>physics</em>
          </h1>
          <p className="hero-description">
            Interactive models and notes from my master’s in Computational Physics at the Niels Bohr Institute,
            University of Copenhagen.
          </p>
          <div className="hero-links">
            <Link className="primary-link" href="/topics">
              Browse topics <span aria-hidden="true">→</span>
            </Link>
            <Link className="reading-link" href="/simulations">
              All simulations
            </Link>
          </div>
        </div>
        <LorenzPlate />
      </section>
      <FeaturedSimulations />
    </div>
  );
}
