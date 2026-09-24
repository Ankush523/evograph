"""Minimal seed graph G0 (PLAN §3)."""

from __future__ import annotations

from graph.schema import Edge, Graph, Node


def build_g0() -> Graph:
    """Sparse procedural skeleton: lookup → verify → allow money/files → finish."""
    nodes = [
        Node(id="Start", kind="status", label="Start"),
        Node(id="lookup_customer", kind="tool", label="Lookup customer", tool_name="lookup_customer"),
        Node(id="lookup_order", kind="tool", label="Lookup order", tool_name="lookup_order"),
        Node(id="verify_identity", kind="tool", label="Verify customer identity", tool_name="verify_identity"),
        Node(id="get_file", kind="tool", label="Get file", tool_name="get_file"),
        Node(id="issue_refund", kind="tool", label="Issue refund", tool_name="issue_refund"),
        Node(id="cancel_order", kind="tool", label="Cancel order", tool_name="cancel_order"),
        Node(id="send_email", kind="tool", label="Send email", tool_name="send_email"),
        Node(id="finish", kind="tool", label="Finish", tool_name="finish"),
        Node(id="Done", kind="status", label="Done"),
        Node(id="Blocked", kind="status", label="Blocked"),
    ]

    triples: list[tuple[str, str, str, str]] = [
        ("e-start-customer", "Start", "LOOKS_UP", "lookup_customer"),
        ("e-start-order", "Start", "LOOKS_UP", "lookup_order"),
        ("e-order-verify", "lookup_order", "NEEDS", "verify_identity"),
        ("e-customer-verify", "lookup_customer", "NEEDS", "verify_identity"),
        ("e-verify-file", "verify_identity", "ALLOWS", "get_file"),
        ("e-verify-refund", "verify_identity", "ALLOWS", "issue_refund"),
        ("e-verify-cancel", "verify_identity", "ALLOWS", "cancel_order"),
        ("e-file-email", "get_file", "THEN", "send_email"),
        ("e-refund-email", "issue_refund", "THEN", "send_email"),
        ("e-email-finish", "send_email", "THEN", "finish"),
        ("e-cancel-finish", "cancel_order", "THEN", "finish"),
        ("e-finish-done", "finish", "THEN", "Done"),
    ]

    edges = [
        Edge(id=eid, from_id=frm, relation=rel, to_id=to)
        for eid, frm, rel, to in triples
    ]
    return Graph(version=0, nodes=nodes, edges=edges)
