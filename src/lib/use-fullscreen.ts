"use client";

import { useCallback, useEffect, useRef, useState, type RefObject } from "react";

/** Check whether the native Fullscreen API is available (false on iOS iPhone). */
function isFullscreenApiAvailable(): boolean {
  if (typeof document === "undefined") return false;
  return !!(
    document.fullscreenEnabled ||
    (document as unknown as { webkitFullscreenEnabled?: boolean })
      .webkitFullscreenEnabled
  );
}

export function useFullscreen(ref: RefObject<HTMLElement | null>) {
  const [isFullscreen, setIsFullscreen] = useState(false);
  const fallback = useRef<string | null>(null);
  const [isFallback, setIsFallback] = useState(false);

  // ── Native Fullscreen API listeners ──
  useEffect(() => {
    function onFullscreenChange() {
      const fsEl =
        document.fullscreenElement ??
        (document as unknown as { webkitFullscreenElement?: Element })
          .webkitFullscreenElement ??
        null;
      setIsFullscreen(fsEl != null && fsEl === ref.current);
    }

    document.addEventListener("fullscreenchange", onFullscreenChange);
    document.addEventListener("webkitfullscreenchange", onFullscreenChange);
    return () => {
      document.removeEventListener("fullscreenchange", onFullscreenChange);
      document.removeEventListener(
        "webkitfullscreenchange",
        onFullscreenChange,
      );
    };
  }, [ref]);

  useEffect(() => () => {
    if (fallback.current !== null) document.body.style.overflow = fallback.current;
  }, []);

  const toggle = useCallback(() => {
    const el = ref.current;
    if (!el) return;

    // React owns the fallback class so layout changes cannot overwrite it.
    if (!isFullscreenApiAvailable()) {
      if (fallback.current !== null) {
        document.body.style.overflow = fallback.current;
        fallback.current = null;
      } else {
        fallback.current = document.body.style.overflow;
        document.body.style.overflow = "hidden";
      }
      setIsFallback(fallback.current !== null);
      return;
    }

    // ── Native Fullscreen API path ──
    const fsEl =
      document.fullscreenElement ??
      (document as unknown as { webkitFullscreenElement?: Element })
        .webkitFullscreenElement ??
      null;

    if (fsEl) {
      const exitFn =
        document.exitFullscreen?.bind(document) ??
        (document as unknown as { webkitExitFullscreen?: () => Promise<void> })
          .webkitExitFullscreen?.bind(document);
      void exitFn?.();
    } else {
      const requestFn =
        el.requestFullscreen?.bind(el) ??
        (el as unknown as { webkitRequestFullscreen?: () => Promise<void> })
          .webkitRequestFullscreen?.bind(el);
      void requestFn?.();
    }
  }, [ref]);

  return { isFullscreen: isFullscreen || isFallback, isFallback, toggle } as const;
}
