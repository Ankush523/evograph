"use client";

import { useEffect, useState } from "react";
import { useTheme } from "@/hooks/useTheme";

export function ThemeToggle() {
  const { theme, toggleTheme } = useTheme();
  const [mounted, setMounted] = useState(false);

  useEffect(() => {
    setMounted(true);
  }, []);

  const isDark = mounted && theme === "dark";

  return (
    <button
      type="button"
      className="btn btn--compact btn--ghost theme-toggle"
      onClick={toggleTheme}
      aria-pressed={isDark}
      aria-label={isDark ? "Switch to light mode" : "Switch to dark mode"}
      title={isDark ? "Light mode" : "Dark mode"}
      suppressHydrationWarning
    >
      <span className="theme-toggle__icon" aria-hidden suppressHydrationWarning>
        {!mounted ? "◐" : isDark ? "☀" : "☾"}
      </span>
      <span className="theme-toggle__label u-sr-only">Toggle color theme</span>
    </button>
  );
}