"""JSON schemas for Acme Support Desk tools (solver-facing)."""

from __future__ import annotations

from typing import Any

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "lookup_customer",
        "description": "Look up a customer by email or customer_id.",
        "parameters": {
            "type": "object",
            "properties": {
                "email": {"type": "string"},
                "customer_id": {"type": "string"},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "lookup_order",
        "description": "Look up an order by order_id.",
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string"},
            },
            "required": ["order_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "verify_identity",
        "description": (
            "Verify customer identity with last4 of payment method "
            "or email_code. Required before money or file access."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "customer_id": {"type": "string"},
                "last4": {"type": "string"},
                "email_code": {"type": "string"},
            },
            "required": ["customer_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_file",
        "description": "Fetch a file by file_id. Requires identity verification.",
        "parameters": {
            "type": "object",
            "properties": {
                "file_id": {"type": "string"},
            },
            "required": ["file_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "issue_refund",
        "description": (
            "Issue a refund for an order. Requires identity verification; "
            "amount must not exceed paid; cannot refund twice."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string"},
                "amount": {"type": "number"},
            },
            "required": ["order_id", "amount"],
            "additionalProperties": False,
        },
    },
    {
        "name": "cancel_order",
        "description": (
            "Cancel an order. Forbidden if already shipped. "
            "Requires identity verification."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string"},
            },
            "required": ["order_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "send_email",
        "description": "Send an email using a template and payload.",
        "parameters": {
            "type": "object",
            "properties": {
                "to": {"type": "string"},
                "template": {"type": "string"},
                "payload": {"type": "object"},
            },
            "required": ["to", "template"],
            "additionalProperties": False,
        },
    },
    {
        "name": "add_note",
        "description": "Add a scratch note. Does not affect score.",
        "parameters": {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
            },
            "required": ["text"],
            "additionalProperties": False,
        },
    },
    {
        "name": "finish",
        "description": "End the episode with a short summary.",
        "parameters": {
            "type": "object",
            "properties": {
                "summary": {"type": "string"},
            },
            "required": ["summary"],
            "additionalProperties": False,
        },
    },
]


def tool_names() -> list[str]:
    return [t["name"] for t in TOOL_SCHEMAS]


def get_tool_schema(name: str) -> dict[str, Any] | None:
    for schema in TOOL_SCHEMAS:
        if schema["name"] == name:
            return schema
    return None
