import * as React from 'react';
import * as SliderPrimitive from '@radix-ui/react-slider';

import { cn } from '@/lib/utils';

const Slider = React.forwardRef<
  React.ElementRef<typeof SliderPrimitive.Root>,
  React.ComponentPropsWithoutRef<typeof SliderPrimitive.Root>
>(({ className, 'aria-label': label, 'aria-labelledby': labelledBy, ...props }, ref) => {
  const thumb = React.useRef<HTMLSpanElement>(null);
  const id = React.useId();
  // Radix exposes the thumb as the slider. Associate the visible parameter
  // label, whether it wraps the control or sits directly before its track.
  React.useLayoutEffect(() => {
    if (label || labelledBy || !thumb.current) return;
    const root = thumb.current.closest('[data-parameter]');
    const caption = root?.closest('label') ?? root?.previousElementSibling;
    if (!(caption instanceof HTMLLabelElement)) return;
    if (!caption.id) caption.id = id;
    thumb.current.setAttribute('aria-labelledby', caption.id);
  }, [id, label, labelledBy]);

  return (
    <SliderPrimitive.Root
      ref={ref}
      data-parameter=""
      className={cn(
        'group relative flex w-full touch-none select-none items-center cursor-pointer min-h-11',
        className
      )}
      {...props}
    >
      <SliderPrimitive.Track className="relative h-0.5 w-full grow bg-[var(--border-strong)]">
        <SliderPrimitive.Range className="absolute h-full bg-flare" />
      </SliderPrimitive.Track>
      <SliderPrimitive.Thumb
        ref={thumb}
        aria-label={label}
        aria-labelledby={labelledBy}
        className="slider-thumb block h-5 w-3 bg-flare hover:bg-lava group-data-[disabled]:opacity-50 disabled:pointer-events-none"
      />
    </SliderPrimitive.Root>
  );
});
Slider.displayName = SliderPrimitive.Root.displayName;

export { Slider };
