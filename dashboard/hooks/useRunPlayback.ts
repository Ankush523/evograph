"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";

export type TraceAction = {
  t?: number;
  tool: string;
  node?: string | null;
  ok?: boolean;
  observation?: string;
};

const STEP_MS = 800;

function terminalNodeId(score: number, outcome: string, enforcedBlocks: number): string {
  if (outcome === "policy_violation" || enforcedBlocks > 0) {
    return score > 0 ? "Done" : "Blocked";
  }
  return score > 0 ? "Done" : "Blocked";
}

export function useRunPlayback(stepMs: number = STEP_MS) {
  const [steps, setSteps] = useState<TraceAction[]>([]);
  const [displayIndex, setDisplayIndex] = useState(-1);
  const [playing, setPlaying] = useState(false);
  const [terminalHighlight, setTerminalHighlight] = useState<string | null>(null);
  const [traceMeta, setTraceMeta] = useState<Record<string, unknown> | null>(null);

  const stepsRef = useRef<TraceAction[]>([]);
  const displayRef = useRef(-1);
  const playingRef = useRef(false);
  const runActiveRef = useRef(false);
  const outcomeRef = useRef<{
    score: number;
    outcome: string;
    enforced_blocks: number;
  } | null>(null);
  const timerRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const sawStartRef = useRef(false);
  const atLastPauseRef = useRef(false);

  const clearTimer = useCallback(() => {
    if (timerRef.current) {
      clearInterval(timerRef.current);
      timerRef.current = null;
    }
  }, []);

  const tryFinish = useCallback(() => {
    const outcome = outcomeRef.current;
    if (!outcome) return false;
    const last = stepsRef.current.length - 1;
    if (displayRef.current < last) return false;
    if (stepsRef.current.length === 0) {
      setTerminalHighlight(terminalNodeId(outcome.score, outcome.outcome, outcome.enforced_blocks));
    } else if (displayRef.current >= last) {
      setTerminalHighlight(terminalNodeId(outcome.score, outcome.outcome, outcome.enforced_blocks));
    } else {
      return false;
    }
    playingRef.current = false;
    setPlaying(false);
    runActiveRef.current = false;
    clearTimer();
    return true;
  }, [clearTimer]);

  const tick = useCallback(() => {
    if (!playingRef.current) return;

    if (!sawStartRef.current) {
      sawStartRef.current = true;
      displayRef.current = -1;
      setDisplayIndex(-1);
      setTerminalHighlight(null);
      return;
    }

    if (stepsRef.current.length === 0) {
      if (outcomeRef.current && runActiveRef.current) {
        tryFinish();
      }
      return;
    }

    if (displayRef.current < stepsRef.current.length - 1) {
      atLastPauseRef.current = false;
      const next = displayRef.current + 1;
      displayRef.current = next;
      setDisplayIndex(next);
      setTerminalHighlight(null);
      return;
    }

    if (displayRef.current === stepsRef.current.length - 1 && outcomeRef.current) {
      if (atLastPauseRef.current) {
        tryFinish();
      } else {
        atLastPauseRef.current = true;
      }
      return;
    }

    tryFinish();
  }, [tryFinish]);

  const startTimer = useCallback(() => {
    clearTimer();
    timerRef.current = setInterval(tick, stepMs);
  }, [clearTimer, stepMs, tick]);

  const beginRun = useCallback(() => {
    clearTimer();
    stepsRef.current = [];
    displayRef.current = -1;
    playingRef.current = true;
    runActiveRef.current = true;
    outcomeRef.current = null;
    sawStartRef.current = false;
    atLastPauseRef.current = false;
    setSteps([]);
    setDisplayIndex(-1);
    setPlaying(true);
    setTerminalHighlight(null);
    setTraceMeta(null);
    startTimer();
  }, [clearTimer, startTimer]);

  const ingestLiveEvent = useCallback(
    (msg: Record<string, unknown>) => {
      if (!runActiveRef.current) return;

      if (msg.type === "step" || msg.type === "block") {
        const action: TraceAction = {
          t: typeof msg.t === "number" ? msg.t : undefined,
          tool: String(msg.tool ?? ""),
          node: (msg.node as string | null | undefined) ?? null,
          ok: msg.type === "step" ? Boolean(msg.ok) : false,
          observation:
            typeof msg.observation === "string" ? msg.observation : undefined,
        };
        stepsRef.current = [...stepsRef.current, action];
        setSteps(stepsRef.current);
      }

      if (msg.type === "score") {
        outcomeRef.current = {
          score: Number(msg.score ?? 0),
          outcome: String(msg.outcome ?? ""),
          enforced_blocks: Number(msg.enforced_blocks ?? 0),
        };
        if (stepsRef.current.length === 0) {
          tryFinish();
        }
      }
    },
    [tryFinish],
  );

  const applyTrace = useCallback(
    (trace: Record<string, unknown> | null) => {
      if (!trace) return;
      const actions = (trace.actions as TraceAction[]) ?? [];
      if (actions.length >= stepsRef.current.length) {
        stepsRef.current = actions;
        setSteps(actions);
      }
      outcomeRef.current = {
        score: Number(trace.score ?? 0),
        outcome: String(trace.outcome ?? ""),
        enforced_blocks: Number(trace.enforced_blocks ?? 0),
      };
      setTraceMeta(trace);
      if (displayRef.current >= stepsRef.current.length - 1 && stepsRef.current.length > 0) {
        tryFinish();
      }
    },
    [tryFinish],
  );

  const play = useCallback(() => {
    if (stepsRef.current.length === 0 && !outcomeRef.current) return;
    playingRef.current = true;
    setPlaying(true);
    startTimer();
  }, [startTimer]);

  const pause = useCallback(() => {
    playingRef.current = false;
    setPlaying(false);
    clearTimer();
  }, [clearTimer]);

  const reset = useCallback(() => {
    pause();
    stepsRef.current = [];
    displayRef.current = -1;
    outcomeRef.current = null;
    runActiveRef.current = false;
    sawStartRef.current = false;
    setSteps([]);
    setDisplayIndex(-1);
    setTerminalHighlight(null);
    setTraceMeta(null);
  }, [pause]);

  const replay = useCallback(() => {
    displayRef.current = -1;
    sawStartRef.current = false;
    atLastPauseRef.current = false;
    setDisplayIndex(-1);
    setTerminalHighlight(null);
    playingRef.current = true;
    setPlaying(true);
    startTimer();
  }, [startTimer]);

  useEffect(() => () => clearTimer(), [clearTimer]);

  const highlightNode = useMemo(() => {
    if (terminalHighlight) return terminalHighlight;
    if (displayIndex < 0) return "Start";
    const step = steps[displayIndex];
    if (!step) return "Start";
    return step.node || step.tool || "Start";
  }, [displayIndex, steps, terminalHighlight]);

  const visibleStepCount = displayIndex < 0 ? 0 : displayIndex + 1;

  return {
    steps,
    displayIndex,
    visibleStepCount,
    playing,
    highlightNode,
    traceMeta,
    beginRun,
    ingestLiveEvent,
    applyTrace,
    play,
    pause,
    reset,
    replay,
    isRunActive: () => runActiveRef.current,
  };
}