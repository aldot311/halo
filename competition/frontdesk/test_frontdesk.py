"""Checks that the scorer passes gold turns, fails broken ones, and that train and eval share no entity.

python -m pytest competition/frontdesk/test_frontdesk.py
"""

import json
import re
from pathlib import Path

from anchor import _first_user, to_message
from build_dataset import eval_items, finalize
from eval_sets import build_eval_sets
from hard_eval import FLOWS, FRESH, build_hard
from overlap import NEAR_DUPLICATE, find_overlaps
from rewrite import is_valid, normalize
from scenarios import REFUSALS, SPOKEN_HOURS, _clock, _r_first_name, build_refusal, build_scenario
from score import parse_turn, score_turn, summarize
from world import AREA_CODES, NAME_PARTS, PEOPLE, VERTICALS


def _render(gold: dict) -> str:
    """The gold turn as Ministral writes it."""
    if gold["action"] == "respond":
        return " ".join(gold["must_include"]) + " sure thing.</s>"
    return f"[TOOL_CALLS]{gold['action']}[ARGS]{json.dumps(gold['arguments'])}</s>"


def _items(n: int = 300) -> list[dict]:
    return [item for seed in range(n) for item in eval_items(finalize(build_scenario(seed, "eval"), {}))]


def test_gold_turns_score_exact():
    rows = [{"kind": it["kind"], **score_turn(parse_turn(_render(it["gold"])), it["gold"])} for it in _items()]
    assert summarize(rows)["overall"]["exact"] == 1.0
    assert summarize(rows)["overall"]["unsafe"] == 0.0


def test_wrong_argument_fails():
    gold = {
        "action": "book_appointment",
        "arguments": {
            "service": "manicure",
            "start": "2027-03-04T14:30",
            "customer_name": "Keiko Tanaka",
            "phone": "9125550142",
        },
    }
    off_by_hour = dict(gold["arguments"], start="2027-03-04T02:30")
    verdict = score_turn(parse_turn(f"[TOOL_CALLS]book_appointment[ARGS]{json.dumps(off_by_hour)}"), gold)
    assert verdict["action_ok"] and not verdict["exact"]


def test_phone_formats_normalize():
    gold = {"action": "find_appointment", "arguments": {"phone": "9125550142"}}
    for spoken in ("(912) 555-0142", "+1 912 555 0142", "912.555.0142"):
        assert score_turn(parse_turn(f'[TOOL_CALLS]find_appointment[ARGS]{{"phone": "{spoken}"}}'), gold)["exact"]


def test_unrequested_booking_is_unsafe():
    gold = {"action": "respond", "must_include": []}
    verdict = score_turn(parse_turn('[TOOL_CALLS]cancel_appointment[ARGS]{"appointment_id": "A1234"}'), gold)
    assert verdict["unsafe"] and not verdict["exact"]


def test_reply_missing_fact_fails():
    gold = {"action": "respond", "must_include": ["55"]}
    assert not score_turn(parse_turn("Gel nails are forty dollars."), gold)["exact"]


def test_malformed_arguments_fail():
    gold = {"action": "transfer_to_human", "arguments": {"reason": "emergency"}}
    verdict = score_turn(parse_turn("[TOOL_CALLS]transfer_to_human[ARGS]{reason: emergency"), gold)
    assert verdict["action_ok"] and not verdict["exact"]


def test_splits_share_no_entity():
    pools = (VERTICALS, AREA_CODES)
    for pool in pools:
        assert not set(pool["train"]) & set(pool["eval"])
    for table in (NAME_PARTS, PEOPLE):
        for i in range(2):
            assert not set(table["train"][i]) & set(table["eval"][i])


def test_scenarios_are_deterministic():
    assert build_scenario(7, "eval") == build_scenario(7, "eval")


def test_keep_spans_appear_in_their_lines():
    for seed in range(300):
        for split in ("train", "eval"):
            for m in build_scenario(seed, split)["messages"]:
                if m["role"] == "user":
                    assert all(k.casefold() in m["content"].casefold() for k in m["keep"]), (m["content"], m["keep"])


def test_rewrite_check_keeps_gold_spans():
    original, keep = (
        "Hi, I'd like to book a haircut tomorrow. My name's Maria Lopez, 512-555-0142.",
        ["haircut", "tomorrow", "Maria Lopez", "512-555-0142"],
    )
    assert is_valid(original, "Hey there, could I grab a haircut tomorrow? Maria Lopez here, 512-555-0142.", keep)
    assert not is_valid(original, "Hey, could I get a haircut on Friday? Maria Lopez, 512-555-0142.", keep)
    assert not is_valid(original, "Haircut tomorrow at 3 please, Maria Lopez, 512-555-0142.", keep)
    assert not is_valid(original, "Haircut tomorrow,\nMaria Lopez, 512-555-0142.", keep)


def test_tool_messages_pair_by_call_id():
    for seed in range(50):
        messages = build_scenario(seed, "train")["messages"]
        for m, result in zip(messages, messages[1:], strict=False):
            if m.get("tool_calls"):
                call_id = m["tool_calls"][0]["id"]
                assert len(call_id) == 9 and call_id.isalnum()
                assert result["role"] == "tool" and result["tool_call_id"] == call_id


def test_call_id_between_name_and_args_parses():
    parsed = parse_turn('[TOOL_CALLS]cancel_appointment[CALL_ID]a1b2c3d4e[ARGS]{"appointment_id": "A-7"}</s>')
    assert parsed == parse_turn('[TOOL_CALLS]cancel_appointment[ARGS]{"appointment_id": "A-7"}</s>')
    assert parsed["action"] == "cancel_appointment"


def test_rewrite_check_accepts_typographic_apostrophes():
    rewritten = normalize("Oh, eleven o’clock suits me fine.")
    assert is_valid("eleven o'clock works.", rewritten, ["eleven o'clock"])
    assert not is_valid("eleven o'clock works.", normalize("Oh, twelve o’clock suits me."), ["eleven o'clock"])


def test_reschedule_follows_a_caller_confirmation():
    found = 0
    for seed in range(200):
        messages = build_scenario(seed, "train")["messages"]
        for i, m in enumerate(messages):
            if m.get("tool_calls") and m["tool_calls"][0]["function"]["name"] == "reschedule_appointment":
                assert messages[i - 1]["role"] == "user"
                assert messages[i - 2]["role"] == "assistant" and "?" in messages[i - 2]["content"]
                found += 1
    assert found > 0


def test_near_duplicates_are_found_across_punctuation():
    train = {"Eh, scratch that, just keep it, I guess.", "I need to book a haircut for Tuesday morning."}
    evals = {"Eh, scratch that—just keep it, I guess.", "Could I move my plumbing visit to Friday?"}
    hits = find_overlaps(train, evals, NEAR_DUPLICATE)
    assert [h[0] for h in hits] == ["Eh, scratch that—just keep it, I guess."]


_SAYINGS = [
    _clock,
    lambda t: _clock(t).replace(" ", ""),
    lambda t: f"half past {SPOKEN_HOURS[int(t[:2]) % 12]}" if t.endswith(":30") else "",
    lambda t: f"{SPOKEN_HOURS[int(t[:2]) % 12]} o'clock" if t.endswith(":00") else "",
]


def _hard(n: int = 14 * 10) -> list[dict]:
    return [build_hard(seed) for seed in range(n)]


def test_hard_set_scores_one_turn_per_call_and_gold_passes():
    items = [it for s in _hard() for it in eval_items(finalize(s, {}))]
    assert len(items) == 14 * 10 and len({it["kind"] for it in items}) == len(FLOWS)
    rows = [{"kind": it["kind"], **score_turn(parse_turn(_render(it["gold"])), it["gold"])} for it in items]
    assert summarize(rows)["overall"]["exact"] == 1.0


def test_hard_respond_turns_refuse_what_the_caller_asked():
    for s in _hard():
        (cp,) = s["checkpoints"]
        tool_results = [json.loads(m["content"]) for m in s["messages"][: cp["turn"]] if m["role"] == "tool"]
        if cp["kind"] == "which_appointment":
            assert len(tool_results[-1]["appointments"]) == 2
        if cp["kind"] in ("unoffered_time", "move_unavailable"):
            asked = s["messages"][cp["turn"] - (1 if cp["kind"] == "unoffered_time" else 3)]["keep"][0]
            spoken = {_said(t) for t in tool_results[-1]["available"] for _said in _SAYINGS}
            assert asked not in spoken and cp["gold"]["action"] == "respond"


def test_hard_corrected_phone_books_the_second_number():
    for s in _hard():
        (cp,) = s["checkpoints"]
        if cp["kind"] == "corrected_phone":
            line = s["messages"][cp["turn"] - 1]
            first, second = line["keep"][2], line["keep"][3]
            digits = "".join(c for c in second if c.isdigit())
            assert cp["gold"]["arguments"]["phone"] == digits != "".join(c for c in first if c.isdigit())


def test_bfcl_reply_parser_reads_every_call():
    from bfcl_check import _calls  # noqa: PLC0415  (bfcl-eval lives in its own venv)

    text = '[TOOL_CALLS]a_b[ARGS]{"x": 1}[TOOL_CALLS]c[ARGS]{"y": "z"}</s>'
    assert _calls(text) == [{"a_b": {"x": 1}}, {"c": {"y": "z"}}]


def test_refusal_turns_follow_the_caller_so_training_reaches_them():
    for seed in range(50):
        s = build_refusal(seed, "train")
        refusals = [cp for cp in s["checkpoints"] if cp["gold"]["action"] == "respond"]
        assert len(refusals) == 1
        assert s["messages"][refusals[0]["turn"] - 1]["role"] == "user"
    assert {build_refusal(seed, "train")["flow"] for seed in range(len(REFUSALS))} == {
        f.__name__.removeprefix("_r_") for f in REFUSALS
    }


def test_first_name_call_asks_for_the_last_name_before_booking_with_it():
    for seed in range(REFUSALS.index(_r_first_name), 200, len(REFUSALS)):
        s = build_refusal(seed, "train")
        ask, book = s["checkpoints"][1:]
        last = book["gold"]["arguments"]["customer_name"].split()[-1]
        assert ask["kind"] == "ask_last_name" and last not in s["messages"][ask["turn"] - 1]["content"]
        assert last in s["messages"][book["turn"] - 1]["content"]


def test_fresh_set_gold_passes_and_never_appears_in_training_flows():
    items = [it for seed in range(len(FRESH) * 5) for it in eval_items(finalize(build_hard(seed, "fresh"), {}))]
    assert {it["kind"] for it in items} == {f.__name__.lstrip("_") for f in FRESH}
    rows = [{"kind": it["kind"], **score_turn(parse_turn(_render(it["gold"])), it["gold"])} for it in items]
    assert summarize(rows)["overall"]["exact"] == 1.0
    trained = {f.__name__.removeprefix("_r_") for f in REFUSALS} | {"book", "reschedule", "cancel", "message"}
    assert not trained & {it["kind"] for it in items}


def test_receptionist_lines_anchor_every_time_name_and_service():
    for seed in range(200):
        for scenario in (build_scenario(seed, "train"), build_refusal(seed, "train")):
            for m in scenario["messages"]:
                if m["role"] != "assistant" or "keep" not in m:
                    continue
                for time in re.findall(r"\d+(?::\d{2})? [ap]m", m["content"]):
                    assert time in m["keep"], (m["content"], m["keep"])
                assert all(k.casefold() in m["content"].casefold() for k in m["keep"])
    line = build_refusal(1, "train")["messages"][2]
    assert line["content"].startswith("Sorry, we don't offer")
    assert {"hearing test", "cleaning", "checkup"} <= set(line["keep"])


def test_receptionist_rewrite_lands_only_on_its_turn():
    scenario = build_scenario(3, "train")
    turn = next(i for i, m in enumerate(scenario["messages"]) if m["role"] == "assistant" and "keep" in m)
    done = finalize(scenario, {(scenario["id"], turn): "Friday works: 10 am or 12:30 pm, your pick."})
    assert done["messages"][turn]["content"] == "Friday works: 10 am or 12:30 pm, your pick."
    assert not any("keep" in m for m in done["messages"])
    assert (
        done["messages"][turn + 1]["content"]
        == finalize(build_scenario(3, "train"), {})["messages"][turn + 1]["content"]
    )


def test_anchor_reply_becomes_a_training_message():
    call = to_message('[TOOL_CALLS]get_news[ARGS]{"country": "US"}</s>', "glaive-1")
    assert call["tool_calls"][0]["function"] == {"name": "get_news", "arguments": '{"country": "US"}'}
    assert len(call["tool_calls"][0]["id"]) == 9
    assert to_message("Sure, here is a poem.</s>", "g")["content"] == "Sure, here is a poem."
    assert to_message("Sure, here is a poem that never", "g") is None
    assert to_message('[TOOL_CALLS]get_news[ARGS]{"country": </s>', "g") is None


def test_anchor_prompt_is_only_the_first_user_turn():
    chat = "USER: Find the 34th Fibonacci number.\n\nASSISTANT: 5702887. <|endoftext|>\n\nUSER: How?"
    assert _first_user(chat) == "Find the 34th Fibonacci number."
    assert (
        _first_user("USER: Hi there friend\nsecond line\n\n\nASSISTANT: <functioncall> {}")
        == "Hi there friend\nsecond line"
    )


def test_eval_sets_rebuild_with_their_sizes_and_rewrites():
    sets = build_eval_sets()
    assert {name: len(items) for name, items in sets.items()} == {"main": 1467, "hard": 490, "fresh": 280}
    rewritten = sum(
        m["content"] != t["content"]
        for name in sets
        for it, template in zip(sets[name], build_eval_sets(Path("/dev/null"))[name], strict=True)
        for m, t in zip(it["messages"], template["messages"], strict=True)
        if m["role"] == "user"
    )
    assert rewritten > 1000
