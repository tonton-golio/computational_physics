'use client';

import type { ReactNode, CSSProperties, ComponentPropsWithRef } from 'react';

// Only geometry belongs to the individual renderer. The shared stylesheet
// owns the frame and promotes this slot when its host enters fullscreen.
export function SimulationMain({
  children,
  className,
  style,
  scaleMode = 'fill',
}: {
  children: ReactNode;
  className?: string;
  style?: CSSProperties;
  scaleMode?: 'fill' | 'contain';
}) {
  return (
    <div data-sim-slot="main" data-fs-scale={scaleMode} className={className} style={style}>
      {children}
    </div>
  );
}

// Keep the native canvas ref so renderers retain their own draw and event loops.
export function SimulationCanvas(
  props: ComponentPropsWithRef<'canvas'> & { 'aria-label': string }
) {
  return <canvas role="img" {...props} />;
}

// A viewBox lets the complete diagram shrink with the figure on narrow screens.
export function SimulationSvg({
  label,
  viewBox,
  maxWidth,
  maxHeight,
  children,
}: {
  label: string;
  viewBox: string;
  maxWidth?: number;
  maxHeight?: number;
  children: ReactNode;
}) {
  return (
    <svg
      role="img"
      aria-label={label}
      viewBox={viewBox}
      style={{ width: maxWidth ?? '100%', maxHeight }}
    >
      {children}
    </svg>
  );
}
