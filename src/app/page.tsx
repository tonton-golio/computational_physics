import Image from "next/image";
import Link from "next/link";
import { TOPIC_ROUTES } from "@/lib/topic-navigation";
import { getOrderedLessonSlugs, isLandingPage } from "@/features/content/topic-lessons";
import { FeaturedSimulations } from "@/components/landing/FeaturedSimulations";

export default function HomePage() {
  const count = TOPIC_ROUTES.reduce((total, { topicId }) =>
    total + getOrderedLessonSlugs(topicId).filter(slug => !isLandingPage(slug)).length, 0);

  return (
    <div className="page-shell">
      <section className="home-hero">
        <div>
          <p className="catalog-meta">{TOPIC_ROUTES.length} topics <span aria-hidden="true">/</span> {count} lessons</p>
          <h1 className="display-title">Computational<br /><em>physics</em></h1>
          <p className="hero-description">Study physical systems through equations, numerical methods and interactive experiments.</p>
          <Link className="primary-link" href="/topics">Browse topics <span aria-hidden="true">→</span></Link>
        </div>
        <Link href="/topics/complex-physics/fractals" className="fractal-plate">
          <Image src="/figures/mandelbrot-boundary.webp" width={1200} height={800} sizes="(min-width: 900px) 48vw, 100vw" preload alt="Spirals along the boundary of the Mandelbrot set, colored by escape time" />
          <div className="plate-caption"><span>Mandelbrot set <small>Boundary detail</small></span><span aria-hidden="true">↗</span></div>
        </Link>
      </section>
      <FeaturedSimulations />
    </div>
  );
}
