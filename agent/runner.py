#!/usr/bin/env python3
"""
JSON subprocess runner for the Glydentify evidence agent.

Called by the Glydentify web backend as a subprocess.  The caller writes
an initial-state JSON file, points --output-dir at a job-specific folder,
and reads progress.json for live status.

Usage
-----
    python runner.py --input /path/to/input.json --output-dir /path/to/output

The initial-state JSON must contain ``input_query``.  Optional additional
fields are passed straight into the LangGraph initial state.  The most
useful optional field is ``glydentify_predictions`` (list of dicts), which
causes report.py to skip internal Glydentify Docker inference.

Exit codes
----------
0  Success (artifacts.json written to output-dir).
1  Agent error (error message written to progress.json).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_progress(output_dir: str, **kwargs) -> None:
    path = os.path.join(output_dir, "progress.json")
    try:
        with open(path) as f:
            current = json.load(f)
    except Exception:
        current = {}
    current.update(kwargs)
    with open(path, "w") as f:
        json.dump(current, f)


def main() -> int:
    parser = argparse.ArgumentParser(description="Glydentify evidence agent JSON runner")
    parser.add_argument("--input", required=True, help="JSON file with initial agent state")
    parser.add_argument("--output-dir", required=True, help="Directory to write artifacts and progress")
    args = parser.parse_args()

    with open(args.input) as f:
        initial_state: dict = json.load(f)

    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    initial_state["session_dir"] = output_dir

    # Resolve the model up front. An unknown name must fail here, loudly, rather
    # than partway through a run: the model is part of the caller's cache key, so
    # silently substituting another would file the report under wrong provenance.
    from src.utils.llm_factory import resolve_model  # noqa: PLC0415

    try:
        initial_state["llm_model"] = resolve_model(initial_state.get("llm_model"))
    except ValueError as exc:
        _write_progress(output_dir, status="error", step="config", error=str(exc))
        print(f"error:{exc}", file=sys.stderr)
        return 1
    print(f"Using LLM: {initial_state['llm_model']}")

    _write_progress(
        output_dir,
        status="running",
        step="starting",
        started_at=_now(),
    )

    try:
        from src.agent import agent  # noqa: PLC0415

        for event in agent.stream(initial_state):
            for node in event:
                print(f"step:{node}", flush=True)
                _write_progress(output_dir, step=node)

        _write_progress(
            output_dir,
            status="complete",
            step="done",
            finished_at=_now(),
        )
        print("done", flush=True)
        return 0

    except Exception as exc:
        import traceback

        _write_progress(output_dir, status="error", error=str(exc), step="error")
        print(f"error:{exc}", file=sys.stderr, flush=True)
        traceback.print_exc(file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    raise SystemExit(main())
