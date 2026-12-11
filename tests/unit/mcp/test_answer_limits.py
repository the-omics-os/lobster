"""Bounds and edge cases of the question a run asks and of the answers it takes.

The live ``needs_decision`` status and the answer path must stay bounded and
must never turn an odd value into a JSON-RPC error or invalid JSON on stdout.
"""

from __future__ import annotations

import io
import json
import threading
from pathlib import Path

import pytest

from lobster.cli_internal import mcp_decision, mcp_stdio
from lobster.cli_internal.mcp_stdio import (
    McpServer,
    RunProgress,
    ThreadRunner,
    ToolError,
)
from lobster.core.runs import Decision
from lobster.services.interaction.component_schemas import DecisionRequest
from tests.unit.mcp.test_answer import (  # noqa: F401  (fixtures)
    SELECT,
    SLIDER,
    answer_args,
    initialize,
    interrupt,
    server,
    start,
    wait_waiting,
)
from tests.unit.mcp.test_run import (  # noqa: F401  (fixtures)
    COMPLETE,
    Hold,
    call,
    data,
    engine,
    run_args,
    wait_terminal,
)

DATA = Path(__file__).parent / "data"


def summary(kind, payload, question="Q?", fallback=None, version=1):
    return {
        "decision_id": "dec_x",
        "request_version": version,
        "question": question,
        "components": [
            {
                "n": 1,
                "component": kind,
                "data": payload,
                "fallback_prompt": question if fallback is None else fallback,
            }
        ],
    }


def raw_tool(server, name, arguments):
    """The whole JSON-RPC reply, for the cases that must not be protocol errors."""
    line = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        }
    )
    return server.handle_line(line)


def refused_text(reply):
    assert "error" not in reply, reply
    assert reply["result"]["isError"] is True, reply
    return reply["result"]["content"][0]["text"]


# the live status is bounded -------------------------------------------------

BIG_OPTIONS = [f"option {i} " + "x" * 50 for i in range(3000)]
BIG_QUESTION = "Which normalization should be used? " * 3000  # 108 KB


def test_view_cuts_question_fallback_and_options():
    shown = mcp_decision.public(
        mcp_decision.view(
            summary(
                "select",
                {"question": BIG_QUESTION, "options": BIG_OPTIONS},
                BIG_QUESTION,
                BIG_QUESTION + "".join(BIG_OPTIONS),
            )
        )
    )
    assert len(json.dumps(shown)) < mcp_stdio.STATUS_MAX_CHARS // 2
    assert shown["decision_id"] == "dec_x" and shown["request_version"] == 1
    assert len(shown["question"]) == mcp_decision.SHOWN_MAX_CHARS
    assert shown["question"].endswith(mcp_decision.CUT)
    assert shown["options"] == BIG_OPTIONS[: mcp_decision.MAX_OPTIONS]
    assert shown["options_truncated"] is True
    assert shown["options_total"] == 3000
    assert "_options" not in json.dumps(shown)


def test_view_cuts_the_fallback_prompt_of_the_kinds_that_keep_it():
    shown = mcp_decision.view(summary("text_input", {}, "Q?", "p" * 50_000))
    assert len(shown["fallback_prompt"]) == mcp_decision.SHOWN_MAX_CHARS
    assert shown["fallback_prompt"].endswith(mcp_decision.CUT)


def ask_view(request):
    """The ``needs_decision`` decision a host sees for typed *request*."""
    decision = Decision(request["decision_id"], "lg_1", "run_1", request)
    return mcp_decision.public(mcp_decision.view(decision.summary()))


def test_a_typed_request_reaches_the_host_with_every_field():
    # A seven-field QC request a model asked over MCP: 8,519 characters, which
    # a fallback_prompt cut at SHOWN_MAX_CHARS ended inside the second field.
    request = json.loads((DATA / "ask_qc_seven_fields.json").read_text())
    shown = ask_view(request)
    text = json.dumps(shown, ensure_ascii=False)
    assert list(shown)[:5] == [
        "decision_id",
        "request_version",
        "question",
        "kind",
        "answer_shapes",
    ]
    assert shown["kind"] == "ask/1"
    assert shown["answer_shapes"] == [
        "the answer in words, covering every field in fields"
    ]
    assert shown["fields"] == request["fields"]
    assert [f["key"] for f in shown["fields"]] == [
        "gene_band",
        "mito_cutoff",
        "count_floor",
        "hb",
        "ribo",
        "doublets",
        "gene_filter",
    ]
    assert shown["checks"] == request["checks"]
    assert mcp_decision.CUT not in text and "fields_left_out" not in shown
    assert len(text) < mcp_stdio.STATUS_MAX_CHARS // 2


def test_a_typed_request_past_the_limits_says_what_it_left_out():
    option = {"id": "o", "label": "L", "details": "d" * 300}
    fields = [
        {
            "key": f"f{n}",
            "type": "choice",
            "question": f"Field {n}?",
            "details": "x" * 10_000,
            "options": [{**option, "id": f"o{i}"} for i in range(60)],
            "default": "o0",
        }
        for n in range(40)
    ]
    request = {
        "schema": "lobster.ask/1",
        "decision_id": "dec_big",
        "request_version": 1,
        "question": "Q?",
        "fields": fields,
    }
    shown = ask_view(request)
    assert len(json.dumps(shown)) < mcp_stdio.STATUS_MAX_CHARS
    first = shown["fields"][0]
    assert first["default"] == "o0" and first["options"][0] == option | {"id": "o0"}
    assert len(first["details"]) == mcp_decision.SHOWN_MAX_CHARS
    assert first["details"].endswith(mcp_decision.CUT)
    assert len(first["options"]) == mcp_decision.MAX_OPTIONS
    assert first["options_truncated"] is True and first["options_total"] == 60
    kept = len(shown["fields"])
    assert 0 < kept < 40 and shown["fields_total"] == 40
    assert shown["fields_left_out"] == [f"f{n}" for n in range(kept, 40)]
    assert "fields_left_out" in shown["fields_left_out_note"]


def test_view_leaves_a_small_question_alone():
    shown = mcp_decision.view(
        summary("select", {"question": "Q?", "options": ["a", "b"]})
    )
    assert shown["options"] == ["a", "b"]
    assert "options_truncated" not in shown and "options_total" not in shown


def test_view_cuts_one_very_long_option_and_a_non_text_option():
    shown = mcp_decision.public(
        mcp_decision.view(
            summary("select", {"options": ["a" * 10_000, {"k": "v" * 10_000}, 3]})
        )
    )
    assert len(json.dumps(shown)) < 5000
    assert shown["options"][0].endswith(mcp_decision.CUT)
    assert shown["options"][1].endswith(mcp_decision.CUT)
    assert shown["options"][2] == 3


def test_an_option_that_was_not_shown_is_still_an_answer():
    decision = mcp_decision.view(
        summary("select", {"options": BIG_OPTIONS, "question": "Q?"})
    )
    assert BIG_OPTIONS[2999] not in decision["options"]
    assert mcp_decision.check_answer(decision, BIG_OPTIONS[2999]) == {
        "selected": BIG_OPTIONS[2999],
        "index": 2999,
    }
    assert mcp_decision.check_answer(decision, {"selected": BIG_OPTIONS[77]}) == {
        "selected": BIG_OPTIONS[77],
        "index": 77,
    }
    with pytest.raises(mcp_decision.BadAnswer) as refused:
        mcp_decision.check_answer(decision, "nope")
    assert len(str(refused.value)) < 1500
    assert "3000" in str(refused.value)


def test_live_status_of_a_huge_question_stays_under_the_status_bound(
    engine, server, tmp_path, data
):
    _opened, script = engine
    script["events"] = [
        interrupt(
            "select",
            {"question": BIG_QUESTION, "options": BIG_OPTIONS},
            BIG_QUESTION + "".join(BIG_OPTIONS),
        )
    ]
    script["resume_events"] = [COMPLETE]
    run_id = start(server, tmp_path, data)
    waiting = wait_waiting(server, run_id)
    text = json.dumps(waiting)
    assert len(text) < mcp_stdio.STATUS_MAX_CHARS
    decision = waiting["decision"]
    assert decision["decision_id"].startswith("dec_")
    assert decision["request_version"] == 1
    assert decision["options_truncated"] is True and "_options" not in text
    # An option past the 50 shown is accepted; one that does not exist is not.
    refused = call(server, "lobster_answer", answer_args(run_id, waiting, "nope"))
    assert refused["error_text"].startswith("bad_answer: 'nope' is not one of")
    reply = call(
        server, "lobster_answer", answer_args(run_id, waiting, BIG_OPTIONS[2999])
    )
    assert reply["answer"] == {"selected": BIG_OPTIONS[2999], "index": 2999}
    assert wait_terminal(server, run_id)["status"] == "completed"


def largest_ask(big_fields, pad="k"):
    """A valid typed request with every list past what is shown and every
    text at its limit: 80 fields with 60 options each (*big_fields*), or 80
    fields with a question only; 60 checks and 60 problems in both. Keys are
    padded with *pad*: a character outside ASCII takes up to twelve in JSON."""
    text = "t" * mcp_decision.SHOWN_MAX_CHARS
    more = mcp_decision.MAX_OPTIONS + 10
    options = [{"id": f"o{i}", "label": text, "details": text} for i in range(more)]

    def key(n):
        return f"f{n:03d}".ljust(mcp_decision.LEFT_OUT_NAME_MAX_CHARS + 20, pad)

    def field(n):
        if big_fields:
            return {"key": key(n), "type": "choice", "question": text,
                    "details": text, "options": options}  # fmt: skip
        if n == 0:  # the field the checks name must be a choice
            return {"key": key(n), "type": "choice", "options": [{"id": "o0"}]}
        return {"key": key(n), "type": "text", "question": text}

    request = {
        "schema": "lobster.ask/1",
        "decision_id": "dec-largest",
        "request_version": 1,
        "question": text,
        "fields": [field(n) for n in range(more + 20)],
        "checks": [{"check": "reason_required", "field": key(0), "options": ["o0"]}]
        * more,
        "problems": [{"path": text, "message": text}] * more,
    }
    DecisionRequest.model_validate(request)
    return {
        "type": "interrupt",
        "interrupt_id": "lg_1",
        "data": {**request, "ask_id": "call_1"},
    }


@pytest.mark.parametrize(
    "big_fields, pad",
    [(True, "k"), (False, "k"), (False, "\u732b"), (False, "\U0001f99e")],
    ids=["big-fields", "many-fields", "cjk-keys", "emoji-keys"],
)
def test_live_status_of_the_largest_typed_request_stays_under_the_status_bound(
    engine, server, tmp_path, data, big_fields, pad
):
    _opened, script = engine
    script.update(events=[largest_ask(big_fields, pad)], resume_events=[COMPLETE])
    run_id = start(server, tmp_path, data)
    waiting = wait_waiting(server, run_id)
    assert len(json.dumps(waiting)) < mcp_stdio.STATUS_MAX_CHARS
    decision = waiting["decision"]
    assert list(decision)[:5] == [
        "decision_id",
        "request_version",
        "question",
        "kind",
        "answer_shapes",
    ]
    assert decision["fields_total"] == 80
    left = decision["fields_left_out"]
    assert len(left) == mcp_decision.MAX_OPTIONS
    assert decision["fields_left_out_truncated"] is True
    assert left[0].startswith(f"f{len(decision['fields']):03d}")
    assert all(
        len(json.dumps(name)) - 2 <= mcp_decision.LEFT_OUT_NAME_MAX_CHARS
        and name.endswith(mcp_decision.CUT)
        for name in left
    )
    assert decision["problems_total"] == 60 and decision["checks_total"] == 60
    assert "fields_left_out_note" in decision and "fallback_prompt" not in decision
    reply = call(server, "lobster_answer", answer_args(run_id, waiting, "all keep"))
    assert reply["outcome"] == "answered"
    assert wait_terminal(server, run_id)["status"] == "completed"


# an answer that arrives after a cancel was asked for ------------------------


class _Manager:
    def __init__(self):
        self.decisions = {}
        self.answers = []

    def answer(self, *args, **kwargs):
        self.answers.append((args, kwargs))
        return object()


def test_submit_refuses_once_the_cancel_event_is_set():
    progress, manager, cancel = RunProgress(), _Manager(), threading.Event()
    progress.begin(lambda: {}, manager)
    # The state the worker leaves while it waits, before it has seen the cancel.
    progress._waiting = {
        "decision_id": "dec_1",
        "request_version": 1,
        "kind": "confirm",
    }
    cancel.set()
    with pytest.raises(ToolError, match="^rejected_cancelled: the run was stopped"):
        progress.submit(
            "run_1", "needs_decision", "dec_1", 1, True, "human", None, "mcp:x", cancel
        )
    assert manager.answers == []
    assert progress._answered is None and progress.is_waiting()


# odd numbers and non-finite values are refusals, never protocol errors ------


@pytest.mark.parametrize("value", [10**400, -(10**400)])
def test_huge_integer_threshold_is_a_bad_answer(value):
    decision = {"kind": "threshold_slider", "min": 0.0, "max": 1.0}
    with pytest.raises(mcp_decision.BadAnswer):
        mcp_decision.check_answer(decision, value)
    with pytest.raises(mcp_decision.BadAnswer):  # no range given: still a refusal
        mcp_decision.check_answer({"kind": "threshold_slider"}, value)


@pytest.mark.parametrize("literal", ["1" + "0" * 400, "NaN", "Infinity", "-Infinity"])
def test_odd_numbers_reach_the_host_as_a_refusal_not_a_protocol_error(
    engine, server, tmp_path, data, literal
):
    _opened, script = engine
    script.update(events=[SLIDER], resume_events=[COMPLETE])
    run_id = start(server, tmp_path, data)
    waiting = wait_waiting(server, run_id)
    decision = waiting["decision"]
    line = (
        '{"jsonrpc":"2.0","id":9,"method":"tools/call","params":{"name":'
        '"lobster_answer","arguments":{"run_id":"%s","decision_id":"%s",'
        '"request_version":1,"source":"model","answer":%s}}}'
        % (run_id, decision["decision_id"], literal)
    )
    reply = server.handle_line(line)
    assert refused_text(reply).startswith("bad_answer:")
    assert (
        call(server, "lobster_status", {"run_id": run_id})["status"] == "needs_decision"
    )
    ok = call(server, "lobster_answer", answer_args(run_id, waiting, 0.5, "model"))
    assert ok["outcome"] == "answered"
    wait_terminal(server, run_id)


def test_non_finite_numbers_inside_an_object_are_refused_for_every_kind(
    engine, server, tmp_path, data
):
    _opened, script = engine
    script.update(
        events=[interrupt("mystery_widget", {"question": "Q?"}, "Q?")],
        resume_events=[COMPLETE],
    )
    run_id = start(server, tmp_path, data)
    waiting = wait_waiting(server, run_id)
    assert waiting["decision"]["kind"] == "mystery_widget"
    decision = waiting["decision"]
    line = (
        '{"jsonrpc":"2.0","id":9,"method":"tools/call","params":{"name":'
        '"lobster_answer","arguments":{"run_id":"%s","decision_id":"%s",'
        '"request_version":1,"source":"model","answer":{"x":[NaN]}}}}'
        % (run_id, decision["decision_id"])
    )
    assert refused_text(server.handle_line(line)).startswith("bad_answer:")
    assert (
        call(server, "lobster_status", {"run_id": run_id})["status"] == "needs_decision"
    )
    call(server, "lobster_cancel", {"run_id": run_id})
    wait_terminal(server, run_id)


class _NaNRunner(mcp_stdio.FakeRunner):
    def status(self, run_id):
        return {"status": "running", "run_id": run_id, "elapsed_s": float("nan")}


def test_a_tool_result_is_never_invalid_json():
    server = McpServer(_NaNRunner())
    reply = raw_tool(server, "lobster_status", {"run_id": "r"})
    text = json.dumps(reply)
    assert "NaN" not in text and "Infinity" not in text
    assert reply["result"]["isError"] is True


# select edge cases (the matching ones are in test_answer.py) ----------------


def test_select_refusal_is_one_line_and_bounded():
    options = [f"opt{i}" for i in range(500)]
    with pytest.raises(mcp_decision.BadAnswer) as refused:
        mcp_decision.check_answer({"kind": "select", "options": options}, "x" * 9000)
    text = str(refused.value)
    assert len(text) < 1200 and "\n" not in text
    assert text.endswith("answer with one option text.")


# answer and comment are bounded ---------------------------------------------


@pytest.mark.parametrize("field", ["answer", "comment"])
def test_text_over_the_limit_is_refused_and_the_limit_is_named(
    engine, server, tmp_path, data, field
):
    _opened, script = engine
    script.update(
        events=[interrupt("text_input", {"question": "Name?"}, "Name?")],
        resume_events=[COMPLETE],
    )
    run_id = start(server, tmp_path, data)
    waiting = wait_waiting(server, run_id)
    limit = mcp_stdio.ANSWER_MAX_CHARS
    assert limit == 4000

    def args(size):
        long = "t" * size
        if field == "answer":
            return answer_args(run_id, waiting, long)
        return answer_args(run_id, waiting, "ok", comment=long)

    too_long = call(server, "lobster_answer", args(limit + 1))
    assert too_long["error_text"] == (
        f"bad_answer: {field} is longer than {limit} characters."
    )
    assert opened_resumes(engine) == []
    assert call(server, "lobster_answer", args(limit))["outcome"] == "answered"
    wait_terminal(server, run_id)


def opened_resumes(engine):
    return engine[0][0]["client"].resumes


def test_reply_echoes_at_most_200_characters_of_the_answer(
    engine, server, tmp_path, data
):
    opened, script = engine
    script.update(
        events=[interrupt("text_input", {"question": "Name?"}, "Name?")],
        resume_events=[COMPLETE],
    )
    run_id = start(server, tmp_path, data)
    waiting = wait_waiting(server, run_id)
    long_answer = "w" * 3000
    reply = call(server, "lobster_answer", answer_args(run_id, waiting, long_answer))
    assert reply["outcome"] == "answered"
    assert len(json.dumps(reply)) < 500
    wait_terminal(server, run_id)
    # The engine still gets the whole answer.
    recorded = opened[0]["client"].resumes[0]["lg_1"]["__lobster_decision__"]["answer"]
    assert recorded == {"answer": long_answer}


def test_a_short_answer_is_echoed_as_recorded():
    assert mcp_stdio._echo({"selected": "CPM", "index": 1}) == {
        "selected": "CPM",
        "index": 1,
    }
    assert len(mcp_stdio._echo({"answer": "w" * 3000})) <= 200 + len(mcp_decision.CUT)


# the recorded decision is not an analysis step ------------------------------


def test_the_recorded_decision_is_not_counted_as_a_step(engine, server, tmp_path, data):
    _opened, script = engine
    hold = Hold("quality_assessment", "ask_user")
    script["events"] = [hold, COMPLETE]
    run_id = start(server, tmp_path, data)
    assert hold.entered.wait(10)
    live = call(server, "lobster_status", {"run_id": run_id})
    # The first turn's own load of the input is the first step.
    assert live["steps_done"] == 2 and live["step"] == "quality_assessment"
    hold.release.set()
    wait_terminal(server, run_id)


def test_only_a_recorded_decision_means_no_step(engine, server, tmp_path, data):
    _opened, script = engine
    hold = Hold("ask_user")
    script["events"] = [hold, COMPLETE]
    run_id = start(server, tmp_path, data)
    assert hold.entered.wait(10)
    live = call(server, "lobster_status", {"run_id": run_id})
    assert live["steps_done"] == 1 and live["step"] == "load_dataset"
    hold.release.set()
    wait_terminal(server, run_id)


# a line that json cannot parse ----------------------------------------------


@pytest.mark.parametrize(
    "line",
    [
        '{"jsonrpc":"2.0","id":1,"method":"ping","params":{"n":' + "9" * 5000 + "}}",
        "[" * 100_000,
    ],
)
def test_an_unparseable_line_is_a_parse_error_and_the_server_keeps_serving(line):
    out = io.StringIO()
    ping = '{"jsonrpc":"2.0","id":2,"method":"tools/list"}'
    stdin = io.StringIO(line + "\n" + ping + "\n")
    assert (
        mcp_stdio.run_mcp_stdio(runner=mcp_stdio.FakeRunner(), stdin=stdin, stdout=out)
        == 0
    )
    first, second = [json.loads(row) for row in out.getvalue().splitlines()]
    assert first["error"]["code"] == mcp_stdio.PARSE_ERROR and first["id"] is None
    assert [tool["name"] for tool in second["result"]["tools"]][:2] == [
        "lobster_overview",
        "lobster_run",
    ]
