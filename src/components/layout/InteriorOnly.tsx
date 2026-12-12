'use client';

import { usePathname } from 'next/navigation';
import type { ReactNode } from 'react';

// The cover has its own navigation. Keep the full site chrome on interior routes.
export function InteriorOnly({ children }: { children: ReactNode }) {
  return usePathname() === '/' ? null : children;
}
