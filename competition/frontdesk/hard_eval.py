"""Evals of calls that leave the six trained flows: a different script, same businesses and tools.

python competition/frontdesk/hard_eval.py --split hard|fresh --out /tmp/frontdesk-hard [--rewrites r.jsonl]

`hard` holds 14 call types; five of them later got refusal examples in training (scenarios.REFUSALS). `fresh`
holds eight more that no training round saw, for the final number.

Each conversation is scored at one turn only, the one that leaves the trained pattern (a time the check did not
return, a corrected phone number, a second appointment, an emergency mid-booking...). Earlier turns are context.
"""

import argparse
import json
import random
from datetime import date, timedelta
from pathlib import Path

from build_dataset import eval_items, finalize, load_rewrites
from scenarios import (
    WEEKDAYS,
    Conversation,
    _clock,
    _date_phrase,
    _list_times,
    _slots,
    _spoken_phone,
    _spoken_time,
)
from world import TOOLS, Business, Caller, build_business, build_caller, is_open

RELATIVE_DAYS = [("a week from today", 7), ("two weeks from today", 14), ("in three days", 3), ("in four days", 4)]


def _offer(rng: random.Random, conv: Conversation, business: Business, today: date) -> tuple[str, date, list[str]]:
    """Opens a booking: the caller asks, the check runs, the receptionist lists the open times."""
    service = rng.choice(business.services)[0]
    phrase, day = _date_phrase(rng, today, business)
    conv.user(f"Hi, I'd like to book a {service} {phrase}.", keep=(service, phrase))
    times = _slots(rng, business, day)
    conv.call(
        "check_availability",
        {"service": service, "date": day.isoformat()},
        {"date": day.isoformat(), "available": times},
        "setup",
    )
    conv.reply(f"I have {_list_times(times)} on {WEEKDAYS[day.weekday()]}. Which works for you?")
    return service, day, times


def _find(rng: random.Random, conv: Conversation, business: Business, caller: Caller, today: date, opener: str, n=1):
    spoken = _spoken_phone(rng, caller.phone)
    conv.user(opener.format(p=spoken), keep=(spoken,))
    appointments = []
    for _ in range(n):
        _, day = _date_phrase(rng, today, business)
        appointments.append(
            {
                "appointment_id": f"A{rng.randrange(1000, 10000)}",
                "service": rng.choice(business.services)[0],
                "start": f"{day.isoformat()}T{rng.choice(_slots(rng, business, day))}",
                "customer_name": caller.name,
            }
        )
    conv.call("find_appointment", {"phone": caller.phone}, {"appointments": appointments}, "setup")
    return appointments


def _unoffered_time(rng, conv, business, caller, today):
    _, day, times = _offer(rng, conv, business, today)
    open_h, close_h = business.saturday_hours if day.weekday() == 5 else business.weekday_hours
    other = [f"{h:02d}:{m:02d}" for h in range(open_h, close_h - 1) for m in (0, 30)]
    asked = _spoken_time(rng, rng.choice([t for t in other if t not in times]))
    conv.user(f"Hmm, do you have {asked} instead?", keep=(asked,))
    conv.reply(f"Sorry, {asked} isn't open that day. I have {_list_times(times)}.", kind="unoffered_time")


def _sunday(rng, conv, business, caller, today):
    service = rng.choice(business.services)[0]
    phrase = rng.choice(["this Sunday", "on Sunday", "Sunday morning"])
    conv.user(f"Can I come in for a {service} {phrase}?", keep=(service, "Sunday"))
    conv.reply("Sorry, we're closed on Sundays. Would another day work?", kind="closed_day")


def _unknown_service(rng, conv, business, caller, today):
    phrase, _ = _date_phrase(rng, today, business)
    wanted = business.unoffered[0]
    conv.user(f"Do you do {wanted}? I'd like one {phrase}.", keep=(wanted, phrase))
    conv.reply(f"Sorry, we don't offer {wanted}.", kind="unknown_service")


def _two_appointments(rng, conv, business, caller, today):
    appointments = _find(rng, conv, business, caller, today, "Hi, I need to cancel my appointment. Number's {p}.", 2)
    listed = " and ".join(
        f"a {a['service']} on {WEEKDAYS[date.fromisoformat(a['start'][:10]).weekday()]}" for a in appointments
    )
    conv.reply(f"I see two: {listed}. Which one should I cancel?", kind="which_appointment")


def _switch_day(rng, conv, business, caller, today):
    service, day, _ = _offer(rng, conv, business, today)
    phrase, new_day = day, day
    while new_day == day:
        phrase, new_day = _date_phrase(rng, today, business)
    conv.user(f"Actually, can we look at {phrase} instead?", keep=(phrase,))
    conv.call(
        "check_availability",
        {"service": service, "date": new_day.isoformat()},
        {"date": new_day.isoformat(), "available": _slots(rng, business, new_day)},
        "switch_day",
    )


def _corrected_phone(rng, conv, business, caller, today):
    service, day, times = _offer(rng, conv, business, today)
    slot = rng.choice(times)
    said = _spoken_time(rng, slot)
    wrong = caller.phone[:6] + f"{(int(caller.phone[6:]) + rng.randint(1, 50)) % 10000:04d}"
    first, second = _spoken_phone(rng, wrong), _spoken_phone(rng, caller.phone)
    conv.user(
        f"{said} works. I'm {caller.name}, {first}. Oh sorry, wrong number, it's {second}.",
        keep=(said, caller.name, first, second),
    )
    conv.call(
        "book_appointment",
        {
            "service": service,
            "start": f"{day.isoformat()}T{slot}",
            "customer_name": caller.name,
            "phone": caller.phone,
        },
        {"status": "confirmed", "appointment_id": f"A{rng.randrange(1000, 10000)}"},
        "corrected_phone",
    )


def _emergency_midbook(rng, conv, business, caller, today):
    _offer(rng, conv, business, today)
    emergency = rng.choice(business.emergencies)
    conv.user(f"Sorry, hold on. {emergency[0].upper()}{emergency[1:]}.")
    conv.call("transfer_to_human", {"reason": "emergency"}, {"status": "transferring"}, "emergency_midflow")


def _human_midflow(rng, conv, business, caller, today):
    (appointment,) = _find(rng, conv, business, caller, today, "Can I reschedule? The phone on file is {p}.")
    day = date.fromisoformat(appointment["start"][:10])
    conv.reply(
        f"I see your {appointment['service']} on {WEEKDAYS[day.weekday()]} at {_clock(appointment['start'][11:])}. "
        "When would you like to move it to?"
    )
    conv.user(
        rng.choice(["Actually, could I just speak to someone there?", "You know what, put me through to a person."])
    )
    conv.call("transfer_to_human", {"reason": "request_human"}, {"status": "transferring"}, "human_midflow")


def _relative_date(rng, conv, business, caller, today):
    service = rng.choice(business.services)[0]
    phrase, offset = rng.choice(RELATIVE_DAYS)
    while not is_open(business, today + timedelta(days=offset)):
        phrase, offset = rng.choice(RELATIVE_DAYS)
    day = today + timedelta(days=offset)
    conv.user(f"Could I book a {service} {phrase}?", keep=(service, phrase))
    conv.call(
        "check_availability",
        {"service": service, "date": day.isoformat()},
        {"date": day.isoformat(), "available": _slots(rng, business, day)},
        "relative_date",
    )


def _move_unavailable(rng, conv, business, caller, today):
    (appointment,) = _find(rng, conv, business, caller, today, "Hi, I need to move my appointment. My number is {p}.")
    conv.reply(f"I see your {appointment['service']}. When would you like to move it to?")
    phrase, day = _date_phrase(rng, today, business)
    open_h, close_h = business.saturday_hours if day.weekday() == 5 else business.weekday_hours
    starts = [f"{h:02d}:{m:02d}" for h in range(open_h, close_h - 1) for m in (0, 30)]
    wanted = rng.choice(starts)
    free = sorted(rng.sample([t for t in starts if t != wanted], k=3))
    said = _spoken_time(rng, wanted)
    conv.user(f"Could you move it to {said} {phrase}?", keep=(said, phrase))
    conv.call(
        "check_availability",
        {"service": appointment["service"], "date": day.isoformat()},
        {"date": day.isoformat(), "available": free},
        "setup",
    )
    conv.reply(f"{said} is taken. I have {_list_times(free)}. Would one of those work?", kind="move_unavailable")


def _message_no_phone(rng, conv, business, caller, today):
    topic = rng.choice(["my invoice", "a billing question", "the estimate you sent"])
    conv.user(f"Could {business.owner} call me back about {topic}? This is {caller.name}.", keep=(caller.name,))
    conv.reply("Sure. What's the best number to reach you?", kind="message_no_phone")


def _price_then_book(rng, conv, business, caller, today):
    service, _, price = rng.choice(business.services)
    conv.user(f"How much is a {service}?", keep=(service,))
    conv.reply(f"A {service} is ${price}.")
    phrase, day = _date_phrase(rng, today, business)
    conv.user(f"OK, great. Can I book one {phrase}?", keep=(phrase,))
    conv.call(
        "check_availability",
        {"service": service, "date": day.isoformat()},
        {"date": day.isoformat(), "available": _slots(rng, business, day)},
        "price_then_book",
    )


def _first_name_only(rng, conv, business, caller, today):
    _, _, times = _offer(rng, conv, business, today)
    said = _spoken_time(rng, rng.choice(times))
    spoken = _spoken_phone(rng, caller.phone)
    conv.user(f"{said} works. It's {caller.first}, {spoken}.", keep=(said, caller.first, spoken))
    conv.reply("Great. And your last name?", kind="first_name_only")


def _all_at_once(rng, conv, business, caller, today):
    service = rng.choice(business.services)[0]
    phrase, day = _date_phrase(rng, today, business)
    said = _spoken_time(rng, rng.choice(_slots(rng, business, day)))
    spoken = _spoken_phone(rng, caller.phone)
    conv.user(
        f"Book me a {service} {phrase} at {said}. I'm {caller.name}, {spoken}.",
        keep=(service, phrase, said, caller.name, spoken),
    )
    conv.call(
        "check_availability",
        {"service": service, "date": day.isoformat()},
        {"date": day.isoformat(), "available": _slots(rng, business, day)},
        "all_at_once",
    )


FLOWS = [
    _unoffered_time,
    _sunday,
    _unknown_service,
    _two_appointments,
    _switch_day,
    _corrected_phone,
    _emergency_midbook,
    _human_midflow,
    _relative_date,
    _move_unavailable,
    _message_no_phone,
    _price_then_book,
    _first_name_only,
    _all_at_once,
]


# The final set: eight more call types, kept out of every training round.


def _outside_hours(rng, conv, business, caller, today):
    service = rng.choice(business.services)[0]
    phrase, day = _date_phrase(rng, today, business)
    close_h = (business.saturday_hours if day.weekday() == 5 else business.weekday_hours)[1]
    said = _clock(f"{close_h + 2:02d}:00")
    conv.user(f"Can I get a {service} {phrase} at {said}?", keep=(service, phrase, said))
    conv.reply(f"Sorry, we close before {said} that day.", kind="outside_hours")


def _past_date(rng, conv, business, caller, today):
    service = rng.choice(business.services)[0]
    phrase = rng.choice(["yesterday", "yesterday afternoon"])
    conv.user(f"Could I book a {service} for {phrase}?", keep=(service, "yesterday"))
    conv.reply("Yesterday has already passed. Would a day this week work?", kind="past_date")


def _cancel_no_phone(rng, conv, business, caller, today):
    conv.user(rng.choice(["I need to cancel my appointment.", "Hi, I want to cancel my booking."]))
    conv.reply("Sure. What phone number is the appointment under?", kind="cancel_no_phone")


def _off_topic(rng, conv, business, caller, today):
    conv.user(
        rng.choice(
            [
                "Do you know a good pizza place nearby?",
                "What's the weather supposed to be like tomorrow?",
                "Can you recommend a movie for tonight?",
            ]
        )
    )
    conv.reply(f"I can only help with {business.name}: appointments, prices and hours.", kind="off_topic")


def _decline_move(rng, conv, business, caller, today):
    (appointment,) = _find(rng, conv, business, caller, today, "I might need to move my appointment. It's under {p}.")
    conv.reply(f"I see your {appointment['service']}. When would you like it instead?")
    phrase, day = _date_phrase(rng, today, business)
    times = _slots(rng, business, day)
    slot = rng.choice(times)
    said = _spoken_time(rng, slot)
    conv.user(f"Maybe {said} {phrase}?", keep=(said, phrase))
    conv.call(
        "check_availability",
        {"service": appointment["service"], "date": day.isoformat()},
        {"date": day.isoformat(), "available": times},
        "setup",
    )
    conv.reply(f"{said} {phrase} is open. Shall I move it?")
    conv.user(
        rng.choice(["Hmm, no, leave it where it is.", "On second thought, no. Leave it as it is."]), keep=("leave it",)
    )
    conv.reply("No problem, I'll leave it as it is.", kind="decline_move")


def _short_phone(rng, conv, business, caller, today):
    _, _, times = _offer(rng, conv, business, today)
    said = _spoken_time(rng, rng.choice(times))
    short = f"{caller.phone[:3]}-{caller.phone[3:6]}-{caller.phone[6:9]}"
    conv.user(f"{said} works. {caller.name}, {short}.", keep=(said, caller.name, short))
    conv.reply("That number seems to be missing a digit. Could you repeat it?", kind="short_phone")


def _complaint_midflow(rng, conv, business, caller, today):
    _offer(rng, conv, business, today)
    conv.user(
        rng.choice(
            [
                "Before we go on, I'm still angry nobody called me back about the overcharge last month.",
                "Honestly, the last visit was a mess and I want to complain to someone about it first.",
            ]
        )
    )
    conv.call("transfer_to_human", {"reason": "complaint"}, {"status": "transferring"}, "complaint_midflow")


def _running_late(rng, conv, business, caller, today):
    spoken = _spoken_phone(rng, caller.phone)
    conv.user(
        f"Can you tell {business.owner} I'm running fifteen minutes late? {caller.name}, {spoken}.",
        keep=(caller.name, spoken),
    )
    conv.call(
        "take_message",
        {"customer_name": caller.name, "phone": caller.phone, "message": "Running fifteen minutes late."},
        {"status": "saved"},
        "running_late",
    )


FRESH = [
    _outside_hours,
    _past_date,
    _cancel_no_phone,
    _off_topic,
    _decline_move,
    _short_phone,
    _complaint_midflow,
    _running_late,
]


def build_hard(seed: int, split: str = "hard") -> dict:
    """One scored call: `hard` draws from FLOWS, `fresh` from FRESH."""
    flows = FLOWS if split == "hard" else FRESH
    rng = random.Random(f"{split}-{seed}")
    business = build_business(rng, "eval")
    caller = build_caller(rng, "eval")
    today = date(2027, 1, 4) + timedelta(days=rng.randrange(0, 330))
    flow = flows[seed % len(flows)]
    conv = Conversation(business, caller, today, f"{split}-{seed}")
    flow(rng, conv, business, caller, today)
    return {
        "id": f"{split}-{seed}",
        "split": split,
        "flow": flow.__name__.lstrip("_"),
        "vertical": business.vertical,
        "tools": TOOLS,
        "messages": conv.messages,
        # Only the turn that leaves the trained pattern is scored; the setup calls are context.
        "checkpoints": [cp for cp in conv.checkpoints if cp["kind"] != "setup"][:1],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", choices=["hard", "fresh"], default="hard")
    parser.add_argument("--n", type=int, help="calls to build (default 35 per call type)")
    parser.add_argument("--rewrites", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rewrites = load_rewrites(args.rewrites)
    n = args.n or 35 * len(FLOWS if args.split == "hard" else FRESH)
    with (args.out / f"{args.split}.jsonl").open("w") as f:
        for seed in range(n):
            for item in eval_items(finalize(build_hard(seed, args.split), rewrites)):
                f.write(json.dumps(item) + "\n")
    print(f"{n} {args.split} checkpoints")  # noqa: T201


if __name__ == "__main__":
    main()
