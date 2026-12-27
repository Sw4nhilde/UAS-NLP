"""End-to-end verification script for TokoCare AI Agent (Core + Open-Domain)."""

from __future__ import annotations

import json
import sys

from agent import LocalQwenBackend, TokoCareAgent
from config import DEFAULT_SAMPLE_TOKENIZATION_TEXT, DEFAULT_SCENARIOS
from tools import clone_default_database


def main() -> int:
    print("Loading LocalQwenBackend...")
    backend = LocalQwenBackend()
    print(f"Loaded backend: {backend.name} ({backend.dtype_label})")

    print("\n=== BPE Tokenization Test ===")
    tokens = backend.tokenize(DEFAULT_SAMPLE_TOKENIZATION_TEXT)
    print(f"Sample text length: {len(DEFAULT_SAMPLE_TOKENIZATION_TEXT)} chars -> {len(tokens)} tokens")
    print(f"Vocab size: {backend.vocab_size():,}")

    agent = TokoCareAgent(backend)
    db = clone_default_database()
    refund_store: dict = {}
    ticket_store: list = []

    failures = 0
    for sc in DEFAULT_SCENARIOS:
        print("\n" + "=" * 70)
        print(f"SCENARIO: {sc['label']} [{sc['group']}]")
        print(f"QUERY   : {sc['query']}")
        result = agent.run(
            user_query=sc["query"],
            history=[],
            database=db,
            refund_store=refund_store,
            ticket_store=ticket_store,
            synthesis_temperature=0.2,
            max_new_tokens=420,
        )
        print(
            f"CATEGORY: {result.parsed_reasoning.get('category')} | "
            f"URGENCY: {result.parsed_reasoning.get('urgency')} | "
            f"ACTION: {result.tool_name}({result.tool_input!r})"
        )
        if result.tool_note:
            print(f"NOTE    : {result.tool_note}")
        print(f"PARSE OK: {result.json_parse_ok} | latency={result.total_latency_ms:.0f} ms")
        if result.tool_result:
            print(f"TOOL OUT: {json.dumps(result.tool_result, ensure_ascii=False)}")
        if result.followup_tool_result:
            print(
                f"FOLLOWUP: {result.followup_tool_name} -> "
                f"{json.dumps(result.followup_tool_result, ensure_ascii=False)}"
            )
        print(f"RESPONSE:\n{result.final_response}")

        ok_action = result.tool_name == sc["expected_action"]
        ok_resi = (
            (result.tool_input or "").upper() == (sc["expected_resi"] or "").upper()
            if sc["expected_action"] == "check_shipping"
            else True
        )
        ok_refund = (
            bool(result.followup_tool_result and result.followup_tool_result.get("approved"))
            if sc["expected_refund"]
            else result.followup_tool_name is None
        )
        print(
            f"CHECKS  : action={'OK' if ok_action else 'FAIL'}, "
            f"resi={'OK' if ok_resi else 'FAIL'}, "
            f"refund={'OK' if ok_refund else 'FAIL'}"
        )
        if not (ok_action and ok_resi and ok_refund):
            failures += 1

    print("\n" + "=" * 70)
    print(f"Refund store entries: {list(refund_store.keys())}")
    print(f"Ticket store entries: {[t.get('ticket_id') for t in ticket_store]}")
    print(f"Failures: {failures}/{len(DEFAULT_SCENARIOS)}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
