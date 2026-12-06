"""`uv run check-unnamed`: send each made-up call trace of `evals/unnamed_calls.json` to the reader of unnamed faults, and count what it found.

Run it after you change the prompt of the reader (`unnamed_faults.PROMPT`), the scrub, or GRADER_MODEL.

- The set has 10 made-up call traces. 6 hold one planted unnamed fault: 3 kinds, and 2 calls with
  different words for each kind. 4 hold none: behaviour by design, a plain call, and a call with a
  fault that a rule of the grader names.
- The calls go to the reader in the order of the file, with one store in memory, as the server does
  after each call. No GitHub target: nothing is sent to GitHub, and the store is gone after the run.
- It prints the planted faults that the reader found, the sightings on the 4 calls with no unnamed
  fault, for each kind whether the second call joined the fault of the first call, and each title.
- `--only ID` sends one call. `--show` prints the texts of each fault, not only its title.
- The exit code is 1 when fewer than `--min-found` planted faults were found (default 4), or when the
  calls with no unnamed fault have more than `--max-false` sightings (default 1). With `--only`, no floor.

Each request goes to GRADER_MODEL and costs money. Each trace is made up; no caller's words are sent.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sqlite3
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ai_call_center.config import Settings, get_settings
from ai_call_center.unnamed_faults import UnnamedFaultStore, report_unnamed_faults

UNNAMED_CALLS = Path("evals") / "unnamed_calls.json"  # made-up call traces with known kinds of fault
MIN_FOUND = 4  # of the 6 planted faults
MAX_FALSE = 1  # sightings on the 4 calls with no unnamed fault


@dataclass
class Tally:
    """What the reader found on the set. `seen` maps the id of each call to the faults that it showed."""

    planted: int = 0  # calls with a planted fault
    found: int = 0  # of those, the calls that showed a fault
    clean: int = 0  # calls with no unnamed fault
    false: int = 0  # sightings on those calls
    kinds: int = 0  # kinds with two calls in the run
    joined: int = 0  # of those, the kinds where the second call showed a fault of the first call
    rows: list[str] = field(default_factory=list)


def tally(calls: list[dict[str, Any]], seen: dict[str, list[int]]) -> Tally:
    """Count the result of a run. A planted call is found when it showed any fault: no code can check that a
    model's title fits the planted kind, so read the titles too."""
    out = Tally()
    firsts: dict[str, str] = {}  # kind -> the id of the first call of that kind
    for call in calls:
        faults, kind = seen.get(call["id"], []), call.get("kind", "")
        if kind:
            out.planted += 1
            out.found += bool(faults)
            out.rows.append(f"  {'found' if faults else 'MISSED':<12}{call['id']:<46}{kind:<18}{', '.join(f'#{fault}' for fault in faults)}")
            if kind in firsts:
                out.kinds += 1
                same = bool(set(seen.get(firsts[kind], [])) & set(faults))
                out.joined += same
                out.rows.append(f"  {'joined' if same else 'NOT JOINED':<12}{call['id']:<46}{kind:<18}{'the fault of' if same else 'no fault of'} {firsts[kind]}")
            else:
                firsts[kind] = call["id"]
        else:
            out.clean += 1
            out.false += len(faults)
            if faults:
                out.rows.append(f"  {'FALSE':<12}{call['id']:<46}{'(none)':<18}{', '.join(f'#{fault}' for fault in faults)}")
    return out


def floor_faults(result: Tally, *, min_found: int, max_false: int) -> list[str]:
    """What is below the floor; empty when the run holds."""
    faults = []
    if result.found < min_found:
        faults.append(f"{result.found} planted fault(s) found, the floor is {min_found}")
    if result.false > max_false:
        faults.append(f"{result.false} sighting(s) on calls with no unnamed fault, the floor allows {max_false}")
    return faults


async def run_set(args: argparse.Namespace, *, settings: Settings | None = None, model: Any = None) -> int:
    """Send each call of the set to the reader, and print the count. `model` replaces GRADER_MODEL in a test."""
    settings = settings or get_settings()
    calls = json.loads(UNNAMED_CALLS.read_text(encoding="utf-8"))["calls"]
    if args.only:
        calls = [call for call in calls if call["id"] == args.only]
        if not calls:
            print(f"No call with the id {args.only} in {UNNAMED_CALLS}.")
            return 1
    if model is None and settings.grader_model:
        from langchain.chat_models import init_chat_model  # here, not at the top: a test gives its own model

        model = init_chat_model(settings.grader_model)
    if model is None:
        print("No grader model: see GRADER_MODEL in .env.")
        return 1
    owner = settings.owner_name.split()[0] if settings.owner_name.strip() else "the owner"
    # No GitHub target, and the reader on: the sightings are only stored, in memory.
    local = settings.model_copy(update={"improve_repo": "", "unnamed_faults": True})
    conn = sqlite3.connect(":memory:")
    store = UnnamedFaultStore(conn)
    seen: dict[str, list[int]] = {}
    for call in calls:
        lines = [line.replace("{owner}", owner) for line in call["lines"]]
        await report_unnamed_faults(local, conn, lines, call_id=call["id"], version="", test=True, failed=call.get("failed", []), agents=call["visited"], model=model)
        seen[call["id"]] = store.faults_of(call["id"])
    result = tally(calls, seen)
    limit = max(1, settings.unnamed_fault_calls)
    faults = {fault.id: fault for fault in store.known(1000)}
    print(f"The reader of unnamed faults ({settings.grader_model if settings.grader_model else 'a test model'}), on {len(calls)} made-up call traces:")
    print(f"  planted faults found: {result.found} of {result.planted}")
    print(f"  sightings on the calls with no unnamed fault: {result.false} on {result.clean} call(s)")
    print(f"  the second call of a kind joined the fault of the first: {result.joined} of {result.kinds}")
    print(f"  faults with {limit} sightings or more (UNNAMED_FAULT_CALLS), so an issue would open: {sum(store.calls(fault) >= limit for fault in faults)}")
    print("\n".join(result.rows))
    print("The faults:" if faults else "No fault was found.")
    for fault in sorted(faults.values(), key=lambda fault: fault.id):
        print(f"  #{fault.id} ({store.calls(fault.id)} call(s), agent {fault.agent or '?'}): {fault.title}")
        if args.show:
            for heading, text in (("happened", fault.happened), ("expected", fault.expected), ("rule", fault.rule)):
                print(f"      {heading}: {text}")
    conn.close()
    if args.only:
        return 0
    below = floor_faults(result, min_found=args.min_found, max_false=args.max_false)
    print(f"The floor: {'; '.join(below) if below else 'it holds'}.")
    return 1 if below else 0


def main() -> None:
    import logging

    parser = argparse.ArgumentParser(description="Send each made-up call trace to the reader of unnamed faults, and count what it found.")
    parser.add_argument("--only", metavar="ID", help="send only this call of the set")
    parser.add_argument("--show", action="store_true", help="print the texts of each fault, not only its title")
    parser.add_argument("--min-found", type=int, default=MIN_FOUND, metavar="N", help=f"fail when fewer than N planted faults are found (default {MIN_FOUND})")
    parser.add_argument("--max-false", type=int, default=MAX_FALSE, metavar="N", help=f"fail when the calls with no unnamed fault have more than N sightings (default {MAX_FALSE})")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    sys.exit(asyncio.run(run_set(args)))


if __name__ == "__main__":
    main()
