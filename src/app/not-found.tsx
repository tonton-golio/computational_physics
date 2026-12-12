import Link from 'next/link';

export default function NotFound() {
  return (
    <div className="min-h-[60vh] flex items-center justify-center px-4">
      <div className="utility-sheet">
        <p className="machine chapter">404 / Outside the domain</p>
        <h1 className="utility-title">Page not found</h1>
        <p className="mt-2 text-sm text-[var(--text-muted)]">
          Find a lesson by topic or search the collection.
        </p>
        <Link href="/topics" className="primary-link">
          Go to topics
        </Link>
      </div>
    </div>
  );
}
