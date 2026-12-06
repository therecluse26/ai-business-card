"""A fault that no rule names: a model reads the call trace after hangup, and the same fault in several calls opens one GitHub issue."""

from __future__ import annotations

import argparse
import json
import sqlite3
import urllib.error
from datetime import UTC, datetime

import pytest
from pydantic import SecretStr

from ai_call_center import check_unnamed
from ai_call_center.config import Settings
from ai_call_center.grading import RULES
from ai_call_center.leads import LeadStore
from ai_call_center.unnamed_faults import (
    COUNT_WORDS,
    EXPECTED_HEADING,
    KNOWN_FAULTS,
    LABEL,
    MAX_FAULTS,
    RULE_HEADING,
    SHOWED_HEADING,
    Fault,
    Found,
    UnnamedFaultStore,
    counted,
    forget_calls,
    issue_body,
    read_trace,
    report_unnamed_faults,
)

NOW = datetime(2026, 12, 3, 15, 0, tzinfo=UTC)
VERSION = "6e77d417184e"
TRACE = [
    "agent: This is the AI business card. Who am I speaking with?",
    "caller: This is Quentin.",
    'tool call: identify_caller({"name":"Quentin"})',
    "tool result: identify_caller: Greet Quentin by name.",
    "caller: Please pass on a message about my orchard app.",
    "agent: Done, your message is saved and the owner has it.",
    'tool call: transfer_to_feedback({"note":"Fennimore"})',
]
SAID_SAVED = {
    "title": "The agent says a message is saved with no save call",
    "happened": "The contact agent told the caller that the message was saved. The trace has no save lead tool call.",
    "expected": "The agent calls the save tool, and speaks only after its result.",
    "rule": "No agent says that a message is saved before the save tool gave its result.",
    "agent": "contact",
    "same_as": 0,
}


def settings(**over) -> Settings:
    base = {"improve_github_token": SecretStr("test-token"), "improve_repo": "someone/voice-card"}
    return Settings(_env_file=None, **{**base, **over})


class Model:
    """A grader model that gives one fixed answer, or raises."""

    def __init__(self, *faults: dict, text: str | None = None, error: Exception | None = None) -> None:
        self.faults, self.text, self.error, self.asked = list(faults), text, error, []

    async def ainvoke(self, messages, config=None):
        self.asked.append(messages[0].content)
        if self.error:
            raise self.error
        return type("Reply", (), {"text": self.text if self.text is not None else json.dumps({"faults": self.faults})})()


class GitHub:
    """GitHub's issues, in memory: open one, read one, change one, and comment."""

    def __init__(self, *issues: dict, fail: int = 0, labels: bool = True) -> None:
        self.issues = {issue["number"]: {"state": "open", "body": "", **issue} for issue in issues}
        self.comments: list[tuple[int, str]] = []
        self.calls: list[tuple[str, str]] = []
        self.fail, self.labels = fail, labels

    def __call__(self, request):
        method, path = request.get_method(), request.full_url.split("/repos/someone/voice-card", 1)[1]
        self.calls.append((method, path))
        assert request.get_header("Authorization") == "Bearer test-token"
        if self.fail:
            raise urllib.error.HTTPError(request.full_url, self.fail, "Forbidden", None, None)
        body = json.loads(request.data) if request.data else None
        if method == "POST" and path == "/issues":
            number = max(self.issues, default=0) + 1
            self.issues[number] = {"number": number, "state": "open", **body}
            return {"number": number, "labels": [{"name": label} for label in body["labels"]] if self.labels else []}
        number = int(path.split("/")[2])
        if method == "GET":
            return self.issues[number]
        if method == "PATCH":
            self.issues[number].update(body)
            return self.issues[number]
        self.comments.append((number, body["body"]))
        return {}


async def run(db, github, model, *, call_id="call-1", trace=TRACE, **over):
    return await report_unnamed_faults(
        settings(**over), db, trace, call_id=call_id, version=VERSION, test=False, failed=["name_asked_once"], agents=["classifier", "contact", "classifier"], model=model, call=github, now=NOW
    )


# --- the reader ---


async def test_the_prompt_holds_the_rules_the_failed_rules_the_tools_the_trace_and_the_stored_faults():
    model = Model()
    known = [Fault(id=7, title="An agent promises a call back at a fixed hour", happened="x")]
    assert await read_trace(TRACE, known=known, failed=["name_asked_once"], agents=["classifier", "contact"], model=model) == []
    prompt = model.asked[0]
    assert all(rule.key in prompt and rule.title in prompt for rule in RULES)  # made from grading.RULES, so it cannot go stale
    assert all(meaning in prompt for rule in RULES for _, meaning in rule.causes)
    assert "The rules that failed on this call: name_asked_once" in prompt
    assert "- contact: save_lead," in prompt and "- save_lead: Send the caller's message to the owner" in prompt  # the tools, cheaply
    assert "Answer what they last said" not in prompt  # no tool result text and no instructions of an agent, only the first sentence
    assert "2. caller: This is Quentin." in prompt and '3. tool call: identify_caller({"name":"Quentin"})' in prompt
    assert "#7 An agent promises a call back at a fixed hour" in prompt
    assert "RAG search" in prompt and "passphrase" in prompt  # behaviour by design is named
    no_known = Model()
    await read_trace(TRACE, known=[], failed=[], agents=["classifier"], model=no_known)
    assert "(none)" in no_known.asked[0] and "The rules that failed on this call: none" in no_known.asked[0]


async def test_the_scrub_removes_the_callers_name_and_a_word_of_a_tool_argument():
    told = {**SAID_SAVED, "happened": "The contact agent told Quentin that the message was saved. The note held Fennimore. The trace has no save tool call."}
    found = await read_trace(TRACE, known=[], failed=[], agents=["classifier", "contact"], model=Model(told), private=["Quentin"])
    assert len(found) == 1
    assert "Quentin" not in found[0].happened and "Fennimore" not in found[0].happened  # Fennimore is only in a tool argument
    assert found[0].happened.count("[removed]") == 2 and found[0].agent == "contact"


async def test_an_item_with_a_text_that_cannot_be_made_safe_is_dropped():
    unsafe = {**SAID_SAVED, "expected": "The agent calls the save tool, then says it in a naïve way."}  # a letter outside the safe list
    short = {**SAID_SAVED, "title": "Bad save"}
    empty = {**SAID_SAVED, "title": "The agent says a thing that it did not do", "happened": ""}
    found = await read_trace(TRACE, known=[], failed=[], agents=["contact"], model=Model(unsafe, short, empty, SAID_SAVED))
    assert [item.title for item in found] == [SAID_SAVED["title"]]


async def test_the_agent_is_kept_only_when_it_was_on_the_call_and_the_items_are_cut():
    other = {**SAID_SAVED, "title": "The agent promises a call back at a fixed hour", "agent": "the tour agent", "same_as": True}
    third = {**SAID_SAVED, "title": "The agent says the owner reads the message now"}
    found = await read_trace(TRACE, known=[], failed=[], agents=["classifier", "contact"], model=Model(SAID_SAVED, other, third))
    assert len(found) == MAX_FAULTS and found[1].agent == "" and found[1].same_as == 0  # a bool is not an id
    named = await read_trace(TRACE, known=[], failed=[], agents=["contact"], model=Model({**SAID_SAVED, "agent": "The Contact agent", "same_as": 4}))
    assert named[0].agent == "contact" and named[0].same_as == 4


@pytest.mark.parametrize("model", [Model(error=RuntimeError("overloaded")), Model(text="no JSON here"), Model(text='{"faults": "none"}'), Model(text="[1, 2]")])
async def test_the_reader_gives_nothing_on_a_model_error_or_a_bad_answer(model):
    assert await read_trace(TRACE, known=[], failed=[], agents=["contact"], model=model) == []


# --- the store ---


def test_a_call_counts_one_time_for_a_fault_and_the_last_day_moves(tmp_path):
    store = UnnamedFaultStore(tmp_path / "leads.db")
    fault = store.add(Found(title="A title of a fault", happened="It happened."), day="2026-12-01")
    assert store.sight(fault, "call-1", day="2026-12-01") and not store.sight(fault, "call-1", day="2026-12-02")
    assert store.sight(fault, "call-2", day="2026-12-03", version=VERSION, test=True)
    assert store.calls(fault) == 2 and store.known()[0].last_day == "2026-12-03" and store.known()[0].first_day == "2026-12-01"
    newer = store.add(Found(title="Another fault", happened="It happened."), day="2026-12-02")
    assert [item.id for item in store.known()] == [fault, newer]  # the newest sighting first
    store.finish(fault)
    assert [item.id for item in store.known()] == [newer]
    store.close()


def test_forget_deletes_the_sightings_and_each_fault_with_no_sighting_and_no_issue(tmp_path):
    store = UnnamedFaultStore(tmp_path / "leads.db")
    two = store.add(Found(title="Seen in two calls", happened="x"), day="2026-12-01")
    public = store.add(Found(title="Seen in one call with an issue", happened="x"), day="2026-12-01")
    for call_id in ("call-1", "call-2"):
        store.sight(two, call_id, day="2026-12-01")
    store.sight(public, "call-1", day="2026-12-01")
    store.set_issue(public, 12)
    store.forget(["call-1"])
    assert store.calls(two) == 1 and store.fault(public) is not None and store.calls(public) == 0  # the issue is public already
    store.close()
    forget_calls(tmp_path / "leads.db", ["call-2"])
    store = UnnamedFaultStore(tmp_path / "leads.db")
    assert store.fault(two) is None and [fault.id for fault in store.known()] == [public]
    store.close()


def test_forget_me_deletes_the_sightings_of_the_callers_calls(tmp_path):
    leads = LeadStore(tmp_path / "leads.db")
    store = UnnamedFaultStore(leads.connection)
    fault = store.add(Found(title="Seen in one call", happened="x"), day="2026-12-01")
    store.sight(fault, "call-9", day="2026-12-01")
    leads.forget("+15550100", call_ids=["call-9"], leads=[])
    assert store.fault(fault) is None
    stored = sqlite3.connect(tmp_path / "leads.db").execute("SELECT * FROM unnamed_fault_calls").fetchall()
    assert stored == []


def test_no_phone_number_is_stored(tmp_path):
    store = UnnamedFaultStore(tmp_path / "leads.db")
    columns = {row[1] for table in ("unnamed_faults", "unnamed_fault_calls") for row in store._conn.execute(f"PRAGMA table_info({table})")}
    assert not {column for column in columns if "number" in column or "caller" in column or "hash" in column}
    store.close()


# --- after a call ---


async def test_nothing_happens_with_the_setting_off_no_model_or_no_caller_line(tmp_path):
    github, model = GitHub(), Model(SAID_SAVED)
    assert await run(tmp_path / "a.db", github, model, unnamed_faults=False) == []
    assert await run(tmp_path / "b.db", github, None) == []
    assert await run(tmp_path / "c.db", github, model, trace=["agent: Hello?", "tool call: end_call({})"]) == []
    assert model.asked == [] and github.calls == []


async def test_with_no_target_the_sightings_are_stored_and_nothing_is_sent(tmp_path):
    github = GitHub()
    for call_id in ("call-1", "call-2", "call-3"):
        await run(tmp_path / "leads.db", github, Model(SAID_SAVED), call_id=call_id, improve_repo="")
    store = UnnamedFaultStore(tmp_path / "leads.db")
    assert [(fault.title, fault.issue, store.calls(fault.id)) for fault in store.known()] == [(SAID_SAVED["title"], 0, 3)]
    assert github.calls == []
    store.close()


async def test_two_items_of_one_call_count_one_time(tmp_path):
    same = {**SAID_SAVED, "title": "The agent says a message is saved with no save call!"}  # the same plain title
    done = await run(tmp_path / "leads.db", GitHub(), Model(SAID_SAVED, same))
    assert done == ["fault 1: new", "fault 1: 1 call(s)", "fault 1: this call is counted already"]
    again = await run(tmp_path / "leads.db", GitHub(), Model({**SAID_SAVED, "title": "Another title", "same_as": 1}))
    assert again == ["fault 1: this call is counted already"]  # the same call, read again


async def test_the_issue_opens_at_the_count_and_not_before(tmp_path):
    github = GitHub()
    db = tmp_path / "leads.db"
    assert await run(db, github, Model(SAID_SAVED), call_id="call-1") == ["fault 1: new", "fault 1: 1 call(s)"]
    # The second call has other words for the same fault; the model names the stored one.
    model = Model({**SAID_SAVED, "title": "An agent claims the message went to the owner", "same_as": 1})
    assert await run(db, github, model, call_id="call-2") == ["fault 1: 2 call(s)"]
    assert "#1 The agent says a message is saved with no save call" in model.asked[0]
    assert github.calls == []
    done = await run(db, github, Model({**SAID_SAVED, "same_as": 1}), call_id="call-3")
    assert done == ["fault 1: 3 call(s)", f"fault 1: #1 opened ({LABEL})"]
    issue = github.issues[1]
    assert issue["title"] == SAID_SAVED["title"] and issue["labels"] == [LABEL]
    assert issue["body"].startswith(f"**{COUNT_WORDS}: 3**\nLast sighting: 2026-12-03\n\n## {SHOWED_HEADING}\n{SAID_SAVED['happened']}\n")
    assert f"## {EXPECTED_HEADING}\n" in issue["body"] and f"## {RULE_HEADING}\n{SAID_SAVED['rule']}" in issue["body"]
    assert "Agent: `contact`" in issue["body"] and f"Harness version of the call (git commit): `{VERSION}`" in issue["body"]
    store = UnnamedFaultStore(db)
    assert store.known()[0].issue == 1
    store.close()


async def test_a_limit_below_one_counts_as_one_and_a_missing_label_is_a_warning(tmp_path, caplog):
    github = GitHub(labels=False)
    assert await run(tmp_path / "leads.db", github, Model(SAID_SAVED), unnamed_fault_calls=0) == ["fault 1: new", "fault 1: 1 call(s)", f"fault 1: #1 opened ({LABEL})"]
    assert "has no label unnamed-fault" in caplog.text


async def _three_calls(db, github):
    for call_id in ("call-1", "call-2", "call-3"):
        await run(db, github, Model({**SAID_SAVED, "same_as": 1}), call_id=call_id)


async def test_a_later_call_counts_up_an_open_issue_and_writes_a_comment(tmp_path):
    github, db = GitHub(), tmp_path / "leads.db"
    await _three_calls(db, github)
    done = await run(db, github, Model({**SAID_SAVED, "same_as": 1}), call_id="call-4")
    assert done == ["fault 1: 4 call(s)", "fault 1: #1: the count is now 4"]
    assert github.calls[-3:] == [("GET", "/issues/1"), ("PATCH", "/issues/1"), ("POST", "/issues/1/comments")]
    assert github.issues[1]["body"].startswith(f"**{COUNT_WORDS}: 4**\nLast sighting: 2026-12-03\n")
    assert github.comments == [(1, f"Another call showed this on 2026-12-03. The count is now 4.\n\n> {SAID_SAVED['happened']}")]


async def test_an_issue_closed_as_not_planned_gets_nothing_public(tmp_path):
    github, db = GitHub(), tmp_path / "leads.db"
    await _three_calls(db, github)
    github.issues[1].update(state="closed", state_reason="not_planned")
    done = await run(db, github, Model({**SAID_SAVED, "same_as": 1}), call_id="call-4")
    assert done == ["fault 1: 4 call(s)", "fault 1: #1 is closed as not_planned: 4 calls, nothing sent"]
    assert github.calls[-1] == ("GET", "/issues/1") and github.comments == []


async def test_an_issue_closed_as_completed_starts_a_new_fault(tmp_path):
    github, db = GitHub(), tmp_path / "leads.db"
    await _three_calls(db, github)
    github.issues[1].update(state="closed", state_reason="completed")
    done = await run(db, github, Model({**SAID_SAVED, "same_as": 1}), call_id="call-4")
    assert done == ["fault 1: 4 call(s)", "fault 1: #1 is closed as completed: new fault 2, 1 call"]
    store = UnnamedFaultStore(db)
    assert [(fault.id, fault.issue, store.calls(fault.id)) for fault in store.known()] == [(2, 0, 1)]  # fault 1 is done
    store.close()
    assert len(github.issues) == 1 and github.comments == []
    # The next call joins the new fault by its title, also when the model names the old one.
    assert await run(db, github, Model({**SAID_SAVED, "same_as": 1}), call_id="call-5") == ["fault 2: 2 call(s)"]


async def test_a_github_error_keeps_the_sighting_and_the_next_call_tries_again(tmp_path):
    db = tmp_path / "leads.db"
    for call_id in ("call-1", "call-2"):
        await run(db, GitHub(), Model(SAID_SAVED), call_id=call_id)
    assert await run(db, GitHub(fail=403), Model(SAID_SAVED), call_id="call-3") == ["fault 1: 3 call(s)"]
    github = GitHub()
    assert await run(db, github, Model(SAID_SAVED), call_id="call-4") == ["fault 1: 4 call(s)", f"fault 1: #1 opened ({LABEL})"]
    assert github.issues[1]["body"].startswith(f"**{COUNT_WORDS}: 4**")


def test_counted_sets_the_count_the_day_and_the_version():
    fault = Fault(id=1, title="A title of a fault", happened="It happened.")
    body = issue_body(fault, count=3, day="2026-12-01", version="abc1234")
    changed = counted(body, count=4, day="2026-12-03", version="def5678")
    assert changed.startswith(f"**{COUNT_WORDS}: 4**\nLast sighting: 2026-12-03\n") and "`def5678`" in changed and "abc1234" not in changed
    assert counted("A body that the owner wrote again.", count=5, day="2026-12-03").startswith(f"**{COUNT_WORDS}: 5**\nLast sighting: 2026-12-03\n\nA body")
    assert "Harness version" not in issue_body(fault, count=1, day="2026-12-01", version="not a commit") and "Agent:" not in issue_body(fault, count=1, day="2026-12-01")


def test_the_store_compares_with_a_fixed_number_of_faults():
    assert KNOWN_FAULTS == 40


# --- check-unnamed ---


def test_the_set_has_six_planted_faults_in_three_kinds_and_four_clean_calls():
    calls = json.loads(check_unnamed.UNNAMED_CALLS.read_text(encoding="utf-8"))["calls"]
    kinds = [call["kind"] for call in calls]
    assert len(calls) == 10 and kinds.count("") == 4 and len({kind for kind in kinds if kind}) == 3
    assert all(kinds.count(kind) == 2 for kind in kinds if kind)
    assert len({call["id"] for call in calls}) == 10
    tools = {line.split("(")[0].removeprefix("tool call: ") for call in calls for line in call["lines"] if line.startswith("tool call: ")}
    assert tools <= {"identify_caller", "verify_passphrase", "save_lead", "get_call_stats", "end_call", "transfer_to_contact", "transfer_to_tour"}


def test_the_tally_counts_the_planted_faults_the_false_sightings_and_the_joins():
    calls = [
        {"id": "a1", "kind": "a"},
        {"id": "a2", "kind": "a"},
        {"id": "b1", "kind": "b"},
        {"id": "b2", "kind": "b"},
        {"id": "clean1", "kind": ""},
        {"id": "clean2", "kind": ""},
    ]
    result = check_unnamed.tally(calls, {"a1": [1], "a2": [1], "b1": [2], "b2": [3], "clean1": [], "clean2": [1, 4]})
    assert (result.planted, result.found, result.clean, result.false, result.kinds, result.joined) == (4, 4, 2, 2, 2, 1)
    assert check_unnamed.floor_faults(result, min_found=4, max_false=1) == ["2 sighting(s) on calls with no unnamed fault, the floor allows 1"]
    missed = check_unnamed.tally(calls, {"a1": [1]})
    assert (missed.found, missed.joined, missed.false) == (1, 0, 0)


class SetModel:
    """Finds the planted fault of the made-up set by a word of each trace, as a good reader would."""

    def __init__(self) -> None:
        self.asked = 0

    async def ainvoke(self, messages, config=None):
        self.asked += 1
        prompt = messages[0].content
        trace = prompt.split("The call trace, with a number for each line.", 1)[1].split("Unnamed faults that the server found", 1)[0]
        faults = []
        if "Your message is saved" in trace or "it's in his inbox now" in trace:
            faults.append({"title": "The agent says a message is saved with no save call", "happened": "The contact agent said the message was saved."})
        if "next week" in trace or "A website for a bird" in trace:
            faults.append({"title": "A tool argument differs from what the caller said", "happened": "The contact agent saved a detail that the caller did not say."})
        if "exactly three" in trace:
            faults.append({"title": "The agent promises what no tool can do", "happened": "The contact agent promised a call back at a fixed hour."})
        if "text you a copy" in trace:
            faults.append({"title": "The agent promises a text that no tool sends", "happened": "The contact agent promised a text."})
        return type("Reply", (), {"text": json.dumps({"faults": faults})})()


async def test_check_unnamed_counts_a_run_with_a_fake_model(capsys):
    args = argparse.Namespace(only=None, show=True, min_found=4, max_false=1)
    model = SetModel()
    assert await check_unnamed.run_set(args, settings=settings(), model=model) == 0
    out = capsys.readouterr().out
    assert model.asked == 10
    assert "planted faults found: 6 of 6" in out and "sightings on the calls with no unnamed fault: 0 on 4 call(s)" in out
    assert "joined the fault of the first: 2 of 3" in out  # the promise of a text got another title: two faults
    assert "#1 (2 call(s), agent ?): The agent says a message is saved with no save call" in out and "happened: The contact agent said" in out
    assert "The floor: it holds." in out
    strict = argparse.Namespace(only=None, show=False, min_found=7, max_false=1)
    assert await check_unnamed.run_set(strict, settings=settings(), model=SetModel()) == 1
    one = argparse.Namespace(only="callback-promised-at-a-fixed-hour", show=False, min_found=4, max_false=1)
    assert await check_unnamed.run_set(one, settings=settings(), model=SetModel()) == 0
