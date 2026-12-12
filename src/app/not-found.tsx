import Link from "next/link";

export default function NotFound() {
  return (
    <div className="min-h-[60vh] flex items-center justify-center px-4">
      <div className="w-full max-w-xl rounded-xl border border-[var(--border-strong)] bg-[var(--surface-1)] p-6 text-[var(--text-strong)]">
        <h1 className="utility-title">Page not found</h1>
        <p className="mt-2 text-sm text-[var(--text-muted)]">Find a lesson by topic or search the collection.</p>
        <Link href="/topics" className="primary-link">
          Go to topics
        </Link>
      </div>
    </div>
  );
}
