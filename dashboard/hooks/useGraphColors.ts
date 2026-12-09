"use client";

import { useEffect, useMemo, useState } from "react";

function varRef(name: string, fallback: string): string {
  if (typeof window === "undefined") return fallback;
  const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return v || fallback;
}

export type GraphColors = {
  canvas: string;
  nodeActiveFill: string;
  nodeActiveStroke: string;
  nodeHoverFill: string;
  nodeHoverStroke: string;
  nodeHoverText: string;
  nodeBlockedFill: string;
  nodeBlockedStroke: string;
  nodeBlockedText: string;
  nodeTerminalFill: string;
  nodeTerminalStroke: string;
  nodeTerminalText: string;
  nodeStatusFill: string;
  nodeStatusStroke: string;
  nodeStatusText: string;
  nodeReasonFill: string;
  nodeReasonStroke: string;
  nodeReasonText: string;
  nodeToolFill: string;
  nodeToolStroke: string;
  nodeToolText: string;
  nodeToolLabel: string;
  edgeEnforced: string;
  edgeEnforcedBright: string;
  edgeEnforcedLabel: string;
  edgeVulnerable: string;
  edgeVulnerableBright: string;
  edgeVulnerableLabel: string;
  edgeNormal: string;
  edgeNormalDim: string;
  edgeNormalLabel: string;
  arrowNormal: string;
  arrowEnforced: string;
  arrowVulnerable: string;
};

function readGraphColors(): GraphColors {
  return {
    canvas: varRef("--graph-bg", "#030303"),
    nodeActiveFill: varRef("--gv-node-active-fill", "#1e3a5f"),
    nodeActiveStroke: varRef("--gv-node-active-stroke", "#e0a15a"),
    nodeHoverFill: varRef("--gv-node-hover-fill", "#1e293b"),
    nodeHoverStroke: varRef("--gv-node-hover-stroke", "#e0a15a"),
    nodeHoverText: varRef("--gv-node-hover-text", "#f1f5f9"),
    nodeBlockedFill: varRef("--gv-node-blocked-fill", "#451a1a"),
    nodeBlockedStroke: varRef("--gv-node-blocked-stroke", "#e07a84"),
    nodeBlockedText: varRef("--gv-node-blocked-text", "#fecaca"),
    nodeTerminalFill: varRef("--graph-node-start", "#1e3a5f"),
    nodeTerminalStroke: varRef("--graph-node-start-border", "#2a4d78"),
    nodeTerminalText: varRef("--gv-node-terminal-text", "#ecfdf5"),
    nodeStatusFill: varRef("--gv-node-status-fill", "#0f172a"),
    nodeStatusStroke: varRef("--gv-node-status-stroke", "#475569"),
    nodeStatusText: varRef("--gv-node-status-text", "#e2e8f0"),
    nodeReasonFill: varRef("--gv-node-reason-fill", "#243044"),
    nodeReasonStroke: varRef("--gv-node-reason-stroke", "#e0a15a"),
    nodeReasonText: varRef("--gv-node-reason-text", "#fbf3ea"),
    nodeToolFill: varRef("--graph-node-surface", "#1a2332"),
    nodeToolStroke: varRef("--graph-node-border", "#64748b"),
    nodeToolText: varRef("--gv-node-tool-text", "#f8fafc"),
    nodeToolLabel: varRef("--gv-node-tool-label", "#94a3b8"),
    edgeEnforced: varRef("--graph-enforced", "#6fbf9a"),
    edgeEnforcedBright: varRef("--gv-edge-enforced-bright", "#b7e4cf"),
    edgeEnforcedLabel: varRef("--gv-edge-enforced-label", "#d7f3e6"),
    edgeVulnerable: varRef("--graph-vulnerable", "#e07a84"),
    edgeVulnerableBright: varRef("--gv-edge-vulnerable-bright", "#f0b4ba"),
    edgeVulnerableLabel: varRef("--gv-edge-vulnerable-label", "#fecaca"),
    edgeNormal: varRef("--graph-edge", "#2f9d62"),
    edgeNormalDim: varRef("--gv-edge-normal-dim", "#1f6b45"),
    edgeNormalLabel: varRef("--gv-edge-normal-label", "#b7e4cf"),
    arrowNormal: varRef("--graph-edge", "#2f9d62"),
    arrowEnforced: varRef("--gv-arrow-enforced", "#6fbf9a"),
    arrowVulnerable: varRef("--gv-arrow-vulnerable", "#e07a84"),
  };
}

export function useGraphColors(): GraphColors {
  const [tick, setTick] = useState(0);

  useEffect(() => {
    const el = document.documentElement;
    const obs = new MutationObserver(() => setTick((n) => n + 1));
    obs.observe(el, { attributes: true, attributeFilter: ["data-theme"] });
    return () => obs.disconnect();
  }, []);

  return useMemo(() => readGraphColors(), [tick]);
}