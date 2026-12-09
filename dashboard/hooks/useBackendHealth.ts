"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { checkBackendHealth, probeBackendWithRetry } from "@/lib/api";

const DEFAULT_INTERVAL_MS = 4000;

export function useBackendHealth(pollMs: number = DEFAULT_INTERVAL_MS) {
  const [online, setOnline] = useState(true);
  const [lastError, setLastError] = useState<string | null>(null);
  const [checking, setChecking] = useState(false);
  const mounted = useRef(true);

  const ping = useCallback(async () => {
    setChecking(true);
    const ok = await checkBackendHealth();
    if (!mounted.current) return ok;
    setOnline(ok);
    if (!ok) {
      setLastError("Backend unreachable at /api/health");
    } else {
      setLastError(null);
    }
    setChecking(false);
    return ok;
  }, []);

  const retryNow = useCallback(async () => {
    setChecking(true);
    const ok = await probeBackendWithRetry(6, 500);
    if (!mounted.current) return ok;
    setOnline(ok);
    setLastError(ok ? null : "Still waiting for FastAPI on port 8000…");
    setChecking(false);
    return ok;
  }, []);

  useEffect(() => {
    mounted.current = true;
    ping();
    const id = setInterval(() => {
      ping();
    }, pollMs);
    return () => {
      mounted.current = false;
      clearInterval(id);
    };
  }, [ping, pollMs]);

  return { online, lastError, checking, ping, retryNow };
}