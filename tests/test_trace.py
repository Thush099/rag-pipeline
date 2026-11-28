"""Tests for the per-stage timing trace reported by the RAG pipeline."""

import json


def test_cli_json_includes_stage_trace(capsys):
    from main import main

    code = main(["--question", "What is DNA?", "--top-k", "2", "--no-rerank", "--json"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    trace = payload["trace"]
    assert set(trace) == {"retrieval_ms", "rerank_ms", "ground_ms", "total_ms"}
    assert all(value >= 0 for value in trace.values())
    assert trace["total_ms"] >= trace["retrieval_ms"]
    assert trace["total_ms"] >= trace["ground_ms"]


def test_cli_console_report_shows_trace(capsys):
    from main import main

    code = main(["--question", "What is DNA?", "--top-k", "2", "--no-rerank"])
    assert code == 0
    assert "Trace:" in capsys.readouterr().out
