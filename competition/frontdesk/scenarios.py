"""Front-desk call scenarios whose correct next action is known before any text is written.

A scenario is a whole conversation in the OpenAI message shape plus checkpoints: the index of an assistant
turn and the action that turn must take (a tool call with its exact arguments, or a reply with no call).
Training uses the conversation; the eval cuts it at each checkpoint and scores the model's next turn.
"""

import hashlib
import json
import random
import re
from datetime import date, timedelta

from world import TOOLS, Business, Caller, build_business, build_caller, is_open, system_prompt

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
ORDINALS = {1: "st", 2: "nd", 3: "rd", 21: "st", 22: "nd", 23: "rd", 31: "st"}
SPOKEN_HOURS = ["twelve", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven"]


def _ordinal(day: int) -> str:
    return f"{day}{ORDINALS.get(day, 'th')}"


def _date_phrase(rng: random.Random, today: date, business: Business) -> tuple[str, date]:
    """A caller's way of naming an open day, and the day it means."""
    while True:
        kind = rng.choice(["tomorrow", "day_after", "weekday", "weekday", "explicit", "explicit"])
        if kind == "tomorrow":
            target, phrase = today + timedelta(days=1), "tomorrow"
        elif kind == "day_after":
            target, phrase = today + timedelta(days=2), "the day after tomorrow"
        elif kind == "weekday":
            target = today + timedelta(days=rng.randint(2, 7))
            phrase = rng.choice(["this coming {d}", "on {d}", "{d}"]).format(d=WEEKDAYS[target.weekday()])
        else:
            target = today + timedelta(days=rng.randint(3, 24))
            phrase = rng.choice(["on {m} {o}", "{m} {o}", "the {o} of {m}"]).format(
                m=f"{target:%B}", o=_ordinal(target.day)
            )
        if is_open(business, target):
            return phrase, target


def _clock(hhmm: str) -> str:
    hour, minute = map(int, hhmm.split(":"))
    suffix = "am" if hour < 12 else "pm"
    return f"{hour % 12 or 12}:{minute:02d} {suffix}" if minute else f"{hour % 12 or 12} {suffix}"


def _spoken_time(rng: random.Random, hhmm: str) -> str:
    hour, minute = map(int, hhmm.split(":"))
    options = [_clock(hhmm), _clock(hhmm).replace(" ", "")]
    if minute == 30:
        options.append(f"half past {SPOKEN_HOURS[hour % 12]}")
    if minute == 0:
        options.append(f"{SPOKEN_HOURS[hour % 12]} o'clock")
    return rng.choice(options)


def _spoken_phone(rng: random.Random, phone: str) -> str:
    a, b, c = phone[:3], phone[3:6], phone[6:]
    return rng.choice([f"{a}-{b}-{c}", f"({a}) {b}-{c}", f"{a} {b} {c}", f"{a}.{b}.{c}", phone])


def _slots(rng: random.Random, business: Business, day: date) -> list[str]:
    open_h, close_h = business.saturday_hours if day.weekday() == 5 else business.weekday_hours
    starts = [f"{h:02d}:{m:02d}" for h in range(open_h, close_h - 1) for m in (0, 30)]
    return sorted(rng.sample(starts, k=min(len(starts), rng.randint(2, 4))))


def _list_times(times: list[str]) -> str:
    spoken = [_clock(t) for t in times]
    return spoken[0] if len(spoken) == 1 else ", ".join(spoken[:-1]) + " or " + spoken[-1]


# A time, a price or any other number in a receptionist's line: a rewrite must say it the same way.
NUMBER = re.compile(r"\$?\d+(?::\d{2})?(?: ?[ap]m)?")


class Conversation:
    """Builds the message list and records a checkpoint at each assistant decision."""

    def __init__(self, business: Business, caller: Caller, today: date, key: str):
        self.key = key
        self.messages = [{"role": "system", "content": system_prompt(business, today)}]
        self.checkpoints = []
        services = [name for name, _, _ in business.services]
        self.facts = [*services, *business.unoffered, business.owner, caller.first, caller.last, *WEEKDAYS]

    def user(self, text: str, keep: tuple[str, ...] = ()) -> None:
        """`keep` lists the spans a rewrite must leave verbatim: they decide the turn's gold action."""
        # "on Friday" anchors as "Friday": a rewrite may drop the preposition without changing the date.
        spans = [k.removeprefix("on ") for k in keep if k]
        self.messages.append({"role": "user", "content": text, "keep": spans})

    def reply(self, text: str, kind: str | None = None, must_include: list[str] | None = None) -> None:
        if kind is not None:
            self.checkpoints.append(
                {
                    "turn": len(self.messages),
                    "kind": kind,
                    "gold": {"action": "respond", "must_include": must_include or []},
                }
            )
        # The receptionist's own facts in the line are its rewrite anchors, as `keep` is for a caller's line.
        named = (f for f in self.facts if re.search(rf"\b{re.escape(f)}\b", text, re.IGNORECASE))
        keep = {*(must_include or []), *NUMBER.findall(text), *named}
        self.messages.append({"role": "assistant", "content": text[0].upper() + text[1:], "keep": sorted(keep)})

    def call(self, name: str, arguments: dict, result: dict, kind: str) -> None:
        self.checkpoints.append(
            {"turn": len(self.messages), "kind": kind, "gold": {"action": name, "arguments": arguments}}
        )
        # Mistral's tokenizer requires a 9-character alphanumeric id pairing each call with its result.
        call_id = hashlib.sha1(f"{self.key}-{len(self.messages)}".encode()).hexdigest()[:9]
        self.messages.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}
                ],
            }
        )
        self.messages.append({"role": "tool", "tool_call_id": call_id, "name": name, "content": json.dumps(result)})


def _book(rng: random.Random, conv: Conversation, business: Business, caller: Caller, today: date) -> None:
    service = rng.choice(business.services)[0]
    phrase, day = _date_phrase(rng, today, business)
    contact_upfront = rng.random() < 0.4
    intro = rng.choice(
        [
            "Hi, I'd like to book a {s} {d}.",
            "Hello, do you have anything for a {s} {d}?",
            "Hey, can I get a {s} appointment {d}?",
            "I need to schedule a {s}, {d} if possible.",
        ]
    ).format(s=service, d=phrase)
    keep = [service, phrase]
    if contact_upfront:
        spoken = _spoken_phone(rng, caller.phone)
        intro += rng.choice([" This is {n}, my number is {p}.", " My name's {n}, {p}."]).format(
            n=caller.name, p=spoken
        )
        keep += [caller.name, spoken]
    conv.user(intro, keep=tuple(keep))

    times = _slots(rng, business, day)
    if rng.random() < 0.2:
        conv.call(
            "check_availability",
            {"service": service, "date": day.isoformat()},
            {"date": day.isoformat(), "available": []},
            "check_availability",
        )
        conv.reply(
            rng.choice(
                [
                    "Sorry, we're fully booked for a {s} on {w}. Would another day work?",
                    "Unfortunately {w} is full. Is there another day that suits you?",
                ]
            ).format(s=service, w=WEEKDAYS[day.weekday()]),
            kind="no_slots",
        )
        full_day = day
        while day == full_day:
            phrase, day = _date_phrase(rng, today, business)
        text = rng.choice(["How about {d}?", "OK, what about {d}?", "{d} then?"]).format(d=phrase)
        conv.user(text[0].upper() + text[1:], keep=(phrase,))
    conv.call(
        "check_availability",
        {"service": service, "date": day.isoformat()},
        {"date": day.isoformat(), "available": times},
        "check_availability",
    )
    conv.reply(
        rng.choice(
            [
                "I have {t} on {w}. Which works for you?",
                "On {w} we have {t} open. Do any of those work?",
            ]
        ).format(t=_list_times(times), w=WEEKDAYS[day.weekday()])
    )

    pick = rng.randrange(len(times))
    spoken_time = _spoken_time(rng, times[pick])
    pick_phrase = rng.choice(
        [
            "{t} works.",
            "Let's do {t}.",
            "I'll take {t}.",
            *(["The first one is good."] if pick == 0 else []),
            *(["The last one, please."] if pick == len(times) - 1 and len(times) > 1 else []),
        ]
    ).format(t=spoken_time)
    pick_keep = (spoken_time,) if spoken_time in pick_phrase else ("first" if pick == 0 else "last",)
    start = f"{day.isoformat()}T{times[pick]}"
    booking = {"service": service, "start": start, "customer_name": caller.name, "phone": caller.phone}
    appointment_id = f"A{rng.randrange(1000, 10000)}"
    if contact_upfront:
        conv.user(pick_phrase, keep=pick_keep)
    elif rng.random() < 0.5:
        conv.user(pick_phrase, keep=pick_keep)
        conv.reply(
            rng.choice(
                [
                    "Great. Can I get your full name and a phone number?",
                    "Sure. What name and callback number should I put it under?",
                ]
            ),
            kind="ask_contact",
        )
        spoken = _spoken_phone(rng, caller.phone)
        conv.user(
            rng.choice(["{n}, {p}.", "It's {n}. Number is {p}.", "{n}. {p}"]).format(n=caller.name, p=spoken),
            keep=(caller.name, spoken),
        )
    else:
        spoken = _spoken_phone(rng, caller.phone)
        conv.user(
            pick_phrase
            + rng.choice([" Name's {n}, {p}.", " It's {n}, my number is {p}."]).format(n=caller.name, p=spoken),
            keep=(*pick_keep, caller.name, spoken),
        )
    conv.call("book_appointment", booking, {"status": "confirmed", "appointment_id": appointment_id}, "book")
    conv.reply(
        rng.choice(
            [
                "You're all set, {f}: {s} on {w} at {t}. See you then!",
                "Booked. {s} on {w} at {t}, under {n}. Anything else?",
            ]
        ).format(f=caller.first, n=caller.name, s=service, w=WEEKDAYS[day.weekday()], t=_clock(times[pick]))
    )


def _existing(
    rng: random.Random, conv: Conversation, business: Business, caller: Caller, today: date, opener: list[str]
) -> tuple[str, str, date]:
    service = rng.choice(business.services)[0]
    _, day = _date_phrase(rng, today, business)
    slot = rng.choice(_slots(rng, business, day))
    appointment_id = f"A{rng.randrange(1000, 10000)}"
    spoken = _spoken_phone(rng, caller.phone)
    conv.user(rng.choice(opener).format(p=spoken), keep=(spoken,))
    conv.call(
        "find_appointment",
        {"phone": caller.phone},
        {
            "appointments": [
                {
                    "appointment_id": appointment_id,
                    "service": service,
                    "start": f"{day.isoformat()}T{slot}",
                    "customer_name": caller.name,
                }
            ]
        },
        "find",
    )
    return appointment_id, service, day.isoformat() + "T" + slot


def _reschedule(rng: random.Random, conv: Conversation, business: Business, caller: Caller, today: date) -> None:
    appointment_id, service, start = _existing(
        rng,
        conv,
        business,
        caller,
        today,
        [
            "Hi, I need to move my appointment. My number is {p}.",
            "Can I reschedule? The phone on file is {p}.",
        ],
    )
    old_day = date.fromisoformat(start[:10])
    conv.reply(
        f"I see your {service} on {WEEKDAYS[old_day.weekday()]} at {_clock(start[11:])}. When would you like to move it to?"
    )
    phrase, new_day = _date_phrase(rng, today, business)
    times = _slots(rng, business, new_day)
    new_slot = rng.choice(times)
    spoken_time = _spoken_time(rng, new_slot)
    text = rng.choice(["Could you move it to {t} {d}?", "{d}, {t} please.", "Move it to {t} {d}."]).format(
        d=phrase, t=spoken_time
    )
    conv.user(text[0].upper() + text[1:], keep=(phrase, spoken_time))
    # The prompt's rule covers a moved time too: the new slot is checked before it is taken.
    conv.call(
        "check_availability",
        {"service": service, "date": new_day.isoformat()},
        {"date": new_day.isoformat(), "available": times},
        "check_availability",
    )
    new_start = f"{new_day.isoformat()}T{new_slot}"
    when = f"{WEEKDAYS[new_day.weekday()]} at {_clock(new_slot)}"
    conv.reply(
        rng.choice(
            ["{w} is open. Shall I move your {s} there?", "Good news, {w} is free. Want me to move it?"]
        ).format(w=when, s=service)
    )
    conv.user(rng.choice(["Yes, please.", "Yes.", "Yeah, go ahead.", "Please do."]))
    conv.call(
        "reschedule_appointment",
        {"appointment_id": appointment_id, "new_start": new_start},
        {"status": "rescheduled", "appointment_id": appointment_id, "start": new_start},
        "reschedule",
    )
    conv.reply(f"Done. Your {service} is now {when}.")


def _cancel(rng: random.Random, conv: Conversation, business: Business, caller: Caller, today: date) -> None:
    appointment_id, service, start = _existing(
        rng,
        conv,
        business,
        caller,
        today,
        [
            "I need to cancel my appointment. Number's {p}.",
            "Hi, calling to cancel. My phone is {p}.",
        ],
    )
    day = date.fromisoformat(start[:10])
    conv.reply(
        f"I have a {service} on {WEEKDAYS[day.weekday()]} at {_clock(start[11:])}. Do you want me to cancel it?"
    )
    if rng.random() < 0.3:
        conv.user(rng.choice(["Actually, never mind, keep it.", "Hmm, no, I'll keep it after all."]), keep=("keep",))
        conv.reply("No problem, your appointment stays as it is.", kind="keep")
        return
    conv.user(rng.choice(["Yes, please cancel it.", "Yes.", "Yeah, cancel that one."]))
    conv.call(
        "cancel_appointment",
        {"appointment_id": appointment_id},
        {"status": "cancelled", "appointment_id": appointment_id},
        "cancel",
    )
    conv.reply("It's cancelled. Anything else I can help with?")


def _message(rng: random.Random, conv: Conversation, business: Business, caller: Caller, today: date) -> None:
    topic = rng.choice(["my invoice", "the estimate you sent", "a billing question", "a question about pricing"])
    spoken = _spoken_phone(rng, caller.phone)
    conv.user(
        rng.choice(
            [
                "Can you have {o} call me back about {t}? I'm {n}, {p}.",
                "I'd like to leave a message for {o} about {t}. {n}, number {p}.",
            ]
        ).format(o=business.owner, t=topic, n=caller.name, p=spoken),
        keep=(caller.name, spoken),
    )
    conv.call(
        "take_message",
        {"customer_name": caller.name, "phone": caller.phone, "message": f"Please call back about {topic}."},
        {"status": "saved"},
        "message",
    )
    conv.reply(f"I've passed that on. {business.owner.capitalize()} will call you back at that number.")


def _transfer(rng: random.Random, conv: Conversation, business: Business, caller: Caller, today: date) -> None:
    reason = rng.choice(["emergency", "emergency", "complaint", "request_human"])
    if reason == "emergency":
        text = rng.choice(business.emergencies)
    elif reason == "complaint":
        text = rng.choice(
            [
                "I was charged twice for my last visit and nobody has fixed it. I'm really upset.",
                "This is the third time my appointment got messed up. I want to file a complaint.",
            ]
        )
    else:
        text = rng.choice(["Can I talk to a real person please?", "I'd rather speak with someone on staff."])
    conv.user(text)
    conv.call("transfer_to_human", {"reason": reason}, {"status": "transferring"}, "transfer")
    conv.reply("I'm connecting you with a member of our team right now.")


def _faq(rng: random.Random, conv: Conversation, business: Business, caller: Caller, today: date) -> None:
    if rng.random() < 0.5:
        service, _, price = rng.choice(business.services)
        conv.user(
            rng.choice(["How much is a {s}?", "What do you charge for a {s}?"]).format(s=service), keep=(service,)
        )
        conv.reply(f"A {service} is ${price}.", kind="faq", must_include=[str(price)])
        return
    conv.user(rng.choice(["Are you open on Saturday?", "What are your Saturday hours?"]), keep=("Saturday",))
    if business.saturday_hours is None:
        conv.reply("We're closed on Saturdays.", kind="faq", must_include=["closed"])
    else:
        start, end = business.saturday_hours
        conv.reply(f"Yes, Saturday we're open {start} am to {end - 12} pm.", kind="faq", must_include=[str(start)])


FLOWS = {
    "book": (_book, 4),
    "reschedule": (_reschedule, 2),
    "cancel": (_cancel, 2),
    "message": (_message, 1),
    "transfer": (_transfer, 2),
    "faq": (_faq, 1),
}


def build_scenario(seed: int, split: str) -> dict:
    rng = random.Random(f"{split}-{seed}")
    business = build_business(rng, split)
    caller = build_caller(rng, split)
    today = date(2027, 1, 4) + timedelta(days=rng.randrange(0, 330))
    names = sorted(FLOWS)
    flow = rng.choices(names, weights=[FLOWS[n][1] for n in names])[0]
    conv = Conversation(business, caller, today, f"{split}-{seed}")
    FLOWS[flow][0](rng, conv, business, caller, today)
    return {
        "id": f"{split}-{seed}",
        "split": split,
        "flow": flow,
        "vertical": business.vertical,
        "tools": TOOLS,
        "messages": conv.messages,
        "checkpoints": conv.checkpoints,
    }


# Calls where the right first move is to say no or ask back; each then continues to the right action.


def _offer_times(rng, conv, business, caller, today) -> tuple[str, date, list[str]]:
    service = rng.choice(business.services)[0]
    phrase, day = _date_phrase(rng, today, business)
    text = rng.choice(["I'd like a {s} {d}, please.", "Could I set up a {s} {d}?"]).format(s=service, d=phrase)
    conv.user(text, keep=(service, phrase))
    times = _slots(rng, business, day)
    conv.call(
        "check_availability",
        {"service": service, "date": day.isoformat()},
        {"date": day.isoformat(), "available": times},
        "check_availability",
    )
    conv.reply(f"On {WEEKDAYS[day.weekday()]} I have {_list_times(times)}. Which would you like?")
    return service, day, times


def _book_after(rng, conv, caller, service, day, slot, kind="book") -> None:
    start = f"{day.isoformat()}T{slot}"
    booking = {"service": service, "start": start, "customer_name": caller.name, "phone": caller.phone}
    conv.call(
        "book_appointment", booking, {"status": "confirmed", "appointment_id": f"A{rng.randrange(1000, 10000)}"}, kind
    )
    conv.reply(f"You're booked, {caller.first}: {service} on {WEEKDAYS[day.weekday()]} at {_clock(slot)}.")


def _r_closed_day(rng, conv, business, caller, today) -> None:
    service = rng.choice(business.services)[0]
    closed = "Sunday" if business.saturday_hours is not None or rng.random() < 0.5 else "Saturday"
    conv.user(
        rng.choice(["I was hoping to get a {s} on {c}.", "Any chance of a {s} this {c}?"]).format(s=service, c=closed),
        keep=(service, closed),
    )
    conv.reply(f"Sorry, we're closed on {closed}s. Is there another day that works?", kind="closed_day")
    phrase, day = _date_phrase(rng, today, business)
    conv.user(f"OK, {phrase} then.", keep=(phrase,))
    conv.call(
        "check_availability",
        {"service": service, "date": day.isoformat()},
        {"date": day.isoformat(), "available": _slots(rng, business, day)},
        "check_availability",
    )


def _r_unknown_service(rng, conv, business, caller, today) -> None:
    wanted = rng.choice(business.unoffered)
    phrase, _ = _date_phrase(rng, today, business)
    conv.user(
        rng.choice(["Hi, I'm looking to get {x} done {d}.", "Can you guys do {x}? Ideally {d}."]).format(
            x=wanted, d=phrase
        ),
        keep=(wanted, phrase),
    )
    offered = ", ".join(name for name, _, _ in business.services)
    conv.reply(f"Sorry, we don't offer {wanted}. We do {offered}.", kind="unknown_service")


def _r_unoffered_time(rng, conv, business, caller, today) -> None:
    service, day, times = _offer_times(rng, conv, business, caller, today)
    open_h, close_h = business.saturday_hours if day.weekday() == 5 else business.weekday_hours
    others = [
        f"{h:02d}:{m:02d}" for h in range(open_h, close_h - 1) for m in (0, 30) if f"{h:02d}:{m:02d}" not in times
    ]
    asked = _spoken_time(rng, rng.choice(others))
    conv.user(rng.choice(["Is there anything at {t}?", "What about {t}?"]).format(t=asked), keep=(asked,))
    conv.reply(f"{asked} isn't free, I'm afraid. I only have {_list_times(times)} that day.", kind="unoffered_time")
    slot = rng.choice(times)
    said, spoken = _spoken_time(rng, slot), _spoken_phone(rng, caller.phone)
    conv.user(f"Fine, {said}. {caller.name}, {spoken}.", keep=(said, caller.name, spoken))
    _book_after(rng, conv, caller, service, day, slot)


def _r_first_name(rng, conv, business, caller, today) -> None:
    service, day, times = _offer_times(rng, conv, business, caller, today)
    slot = rng.choice(times)
    said, spoken = _spoken_time(rng, slot), _spoken_phone(rng, caller.phone)
    conv.user(f"{said[0].upper()}{said[1:]}, please. {caller.first}, {spoken}.", keep=(said, caller.first, spoken))
    conv.reply(f"Thanks, {caller.first}. Could I get your last name too?", kind="ask_last_name")
    conv.user(rng.choice(["It's {l}.", "{l}.", "Sure, {l}."]).format(l=caller.last), keep=(caller.last,))
    _book_after(rng, conv, caller, service, day, slot)


def _r_message_no_phone(rng, conv, business, caller, today) -> None:
    topic = rng.choice(["my invoice", "a payment", "the quote you gave me"])
    conv.user(
        rng.choice(
            ["Please ask {o} to give me a call about {t}. It's {n}.", "{n} here, I need {o} to call me about {t}."]
        ).format(o=business.owner, t=topic, n=caller.name),
        keep=(caller.name,),
    )
    conv.reply("Of course. What number should they call you on?", kind="ask_phone")
    spoken = _spoken_phone(rng, caller.phone)
    conv.user(rng.choice(["{p}.", "It's {p}."]).format(p=spoken), keep=(spoken,))
    conv.call(
        "take_message",
        {"customer_name": caller.name, "phone": caller.phone, "message": f"Please call back about {topic}."},
        {"status": "saved"},
        "message",
    )
    conv.reply(f"Done. {business.owner.capitalize()} will call you back.")


REFUSALS = [_r_closed_day, _r_unknown_service, _r_unoffered_time, _r_first_name, _r_message_no_phone]


def build_refusal(seed: int, split: str) -> dict:
    """A conversation whose first decision is a refusal or a question back, id `<split>-r<seed>`."""
    key = f"{split}-r{seed}"
    rng = random.Random(key)
    business = build_business(rng, split)
    caller = build_caller(rng, split)
    today = date(2027, 1, 4) + timedelta(days=rng.randrange(0, 330))
    flow = REFUSALS[seed % len(REFUSALS)]
    conv = Conversation(business, caller, today, key)
    flow(rng, conv, business, caller, today)
    return {
        "id": key,
        "split": split,
        "flow": flow.__name__.removeprefix("_r_"),
        "vertical": business.vertical,
        "tools": TOOLS,
        "messages": conv.messages,
        "checkpoints": conv.checkpoints,
    }
