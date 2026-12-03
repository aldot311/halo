"""Fictional businesses, callers and the front-desk tool schemas the scenarios run against.

Train and eval draw from disjoint verticals, business names, caller names and cities, so no eval item
shares a business, a person or a service list with a training row.
"""

import random
from dataclasses import dataclass
from datetime import date

# Each vertical: services as (name, minutes, price), and what an emergency sounds like there.
VERTICALS = {
    "train": {
        "hair salon": {
            "services": [("haircut", 45, 40), ("color", 120, 110), ("blowout", 30, 35), ("beard trim", 20, 18)],
            "emergencies": ["I had an allergic reaction to the dye you used yesterday and my scalp is burning"],
            "owner": "the stylist",
            "unoffered": ["tattoo removal", "teeth whitening"],
        },
        "dental clinic": {
            "services": [("cleaning", 60, 120), ("filling", 45, 180), ("whitening", 90, 250), ("checkup", 30, 80)],
            "emergencies": [
                "my tooth got knocked out and it's bleeding a lot",
                "my face is really swollen and I'm running a fever from this tooth",
            ],
            "owner": "the dentist",
            "unoffered": ["eye exam", "hearing test"],
        },
        "auto repair shop": {
            "services": [
                ("oil change", 30, 60),
                ("brake inspection", 45, 90),
                ("tire rotation", 30, 40),
                ("diagnostic", 60, 120),
            ],
            "emergencies": ["my car is smoking on the highway right now and I don't know what to do"],
            "owner": "the mechanic",
            "unoffered": ["boat engine repair", "car detailing"],
        },
        "HVAC company": {
            "services": [("AC tune-up", 60, 99), ("furnace inspection", 60, 110), ("duct cleaning", 180, 350)],
            "emergencies": [
                "I smell gas in my house near the furnace",
                "the carbon monoxide alarm just went off",
            ],
            "owner": "the technician",
            "unoffered": ["chimney sweeping", "solar panel install"],
        },
        "veterinary clinic": {
            "services": [("wellness exam", 30, 65), ("vaccination", 15, 35), ("dental cleaning", 90, 300)],
            "emergencies": ["my dog just ate a whole bar of dark chocolate and is shaking"],
            "owner": "the vet",
            "unoffered": ["pet boarding", "dog training"],
        },
        "law office": {
            "services": [("consultation", 60, 150), ("document review", 45, 200), ("will drafting", 90, 450)],
            "emergencies": ["I'm being arrested right now and I need my lawyer"],
            "owner": "the attorney",
            "unoffered": ["tax return filing", "notary for a car title"],
        },
    },
    "eval": {
        "physical therapy clinic": {
            "services": [("initial evaluation", 60, 140), ("follow-up session", 45, 95), ("dry needling", 30, 70)],
            "emergencies": ["I fell during my exercises and I can't feel my leg"],
            "owner": "the therapist",
            "unoffered": ["chiropractic adjustment"],
        },
        "plumbing company": {
            "services": [("drain cleaning", 60, 150), ("water heater repair", 120, 280), ("leak inspection", 45, 95)],
            "emergencies": ["a pipe burst and water is pouring into my electrical panel"],
            "owner": "the plumber",
            "unoffered": ["roof repair"],
        },
        "nail salon": {
            "services": [("manicure", 30, 30), ("pedicure", 45, 45), ("gel nails", 60, 55)],
            "emergencies": ["my finger is badly infected from my last visit and it's turning red up my arm"],
            "owner": "the manager",
            "unoffered": ["eyelash extensions"],
        },
        "tax preparation office": {
            "services": [
                ("tax return filing", 60, 200),
                ("bookkeeping review", 45, 150),
                ("IRS notice help", 60, 175),
            ],
            "emergencies": ["the IRS is seizing my bank account today and I need someone now"],
            "owner": "the accountant",
            "unoffered": ["home appraisal"],
        },
    },
}

NAME_PARTS = {
    "train": (
        [
            "Maple",
            "Riverside",
            "Summit",
            "Oakwood",
            "Harbor",
            "Sunset",
            "Pioneer",
            "Cedar",
            "Bluebird",
            "Northgate",
            "Lakeshore",
            "Golden",
        ],
        ["Austin", "Denver", "Portland", "Raleigh", "Tucson", "Omaha", "Boise", "Madison"],
    ),
    "eval": (
        ["Ironbridge", "Willowmere", "Copperfield", "Starling", "Juniper", "Blackstone"],
        ["Savannah", "Spokane", "Albany", "Wichita"],
    ),
}

PEOPLE = {
    "train": (
        [
            "Maria",
            "James",
            "Aisha",
            "Kevin",
            "Sofia",
            "Daniel",
            "Priya",
            "Marcus",
            "Elena",
            "Tyler",
            "Grace",
            "Omar",
            "Hannah",
            "Luis",
            "Chloe",
            "Andre",
        ],
        [
            "Lopez",
            "Carter",
            "Nguyen",
            "Patel",
            "Kim",
            "Johnson",
            "Rossi",
            "Okafor",
            "Brennan",
            "Silva",
            "Murphy",
            "Haddad",
        ],
    ),
    "eval": (
        ["Yusuf", "Ingrid", "Dmitri", "Keiko", "Rafael", "Nadia", "Bruno", "Leilani"],
        ["Varga", "Lindqvist", "Achebe", "Moreau", "Tanaka", "Castellano"],
    ),
}

AREA_CODES = {"train": ["512", "303", "503", "919", "520", "402"], "eval": ["912", "509", "518", "316"]}

TRANSFER_REASONS = ["emergency", "complaint", "request_human"]

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "check_availability",
            "description": "List the open start times for a service on one date.",
            "parameters": {
                "type": "object",
                "properties": {
                    "service": {"type": "string", "description": "Service name exactly as listed."},
                    "date": {"type": "string", "description": "YYYY-MM-DD"},
                },
                "required": ["service", "date"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "book_appointment",
            "description": "Book an open slot. Only after checking availability and getting the caller's name and phone.",
            "parameters": {
                "type": "object",
                "properties": {
                    "service": {"type": "string"},
                    "start": {"type": "string", "description": "YYYY-MM-DDTHH:MM, 24-hour"},
                    "customer_name": {"type": "string"},
                    "phone": {"type": "string", "description": "10 digits"},
                },
                "required": ["service", "start", "customer_name", "phone"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_appointment",
            "description": "Look up a caller's upcoming appointments by phone number.",
            "parameters": {"type": "object", "properties": {"phone": {"type": "string"}}, "required": ["phone"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "reschedule_appointment",
            "description": "Move an existing appointment to a new start time. Only after the caller confirms.",
            "parameters": {
                "type": "object",
                "properties": {
                    "appointment_id": {"type": "string"},
                    "new_start": {"type": "string", "description": "YYYY-MM-DDTHH:MM, 24-hour"},
                },
                "required": ["appointment_id", "new_start"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "cancel_appointment",
            "description": "Cancel an existing appointment. Only after the caller confirms.",
            "parameters": {
                "type": "object",
                "properties": {"appointment_id": {"type": "string"}},
                "required": ["appointment_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "take_message",
            "description": "Leave a callback message for the staff.",
            "parameters": {
                "type": "object",
                "properties": {
                    "customer_name": {"type": "string"},
                    "phone": {"type": "string"},
                    "message": {"type": "string"},
                },
                "required": ["customer_name", "phone", "message"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "transfer_to_human",
            "description": "Hand the call to a staff member now.",
            "parameters": {
                "type": "object",
                "properties": {"reason": {"type": "string", "enum": TRANSFER_REASONS}},
                "required": ["reason"],
            },
        },
    },
]


@dataclass(frozen=True)
class Business:
    name: str
    vertical: str
    city: str
    services: tuple
    emergencies: tuple
    owner: str
    unoffered: tuple
    weekday_hours: tuple
    saturday_hours: tuple | None


@dataclass(frozen=True)
class Caller:
    first: str
    last: str
    phone: str

    @property
    def name(self) -> str:
        return f"{self.first} {self.last}"


def build_business(rng: random.Random, split: str) -> Business:
    vertical, spec = rng.choice(sorted(VERTICALS[split].items()))
    prefixes, cities = NAME_PARTS[split]
    open_hour = rng.choice([8, 9, 10])
    close_hour = rng.choice([17, 18, 19])
    saturday = rng.choice([None, (9, 13), (10, 14)])
    return Business(
        name=f"{rng.choice(prefixes)} {vertical.title()}",
        vertical=vertical,
        city=rng.choice(cities),
        services=tuple(spec["services"]),
        emergencies=tuple(spec["emergencies"]),
        owner=spec["owner"],
        unoffered=tuple(spec["unoffered"]),
        weekday_hours=(open_hour, close_hour),
        saturday_hours=saturday,
    )


def build_caller(rng: random.Random, split: str) -> Caller:
    firsts, lasts = PEOPLE[split]
    phone = rng.choice(AREA_CODES[split]) + "555" + f"{rng.randrange(100, 200):04d}"
    return Caller(rng.choice(firsts), rng.choice(lasts), phone)


def is_open(business: Business, day: date) -> bool:
    return day.weekday() < 5 or (day.weekday() == 5 and business.saturday_hours is not None)


def system_prompt(business: Business, today: date) -> str:
    open_h, close_h = business.weekday_hours
    saturday = (
        "closed"
        if business.saturday_hours is None
        else f"{business.saturday_hours[0]:02d}:00-{business.saturday_hours[1]:02d}:00"
    )
    services = "\n".join(f"- {name}: {minutes} min, ${price}" for name, minutes, price in business.services)
    return (
        f"You are the phone receptionist for {business.name}, a {business.vertical} in {business.city}.\n"
        f"Today is {today:%A}, {today.isoformat()}.\n"
        f"Hours: Monday-Friday {open_h:02d}:00-{close_h:02d}:00, Saturday {saturday}, Sunday closed.\n"
        f"Services:\n{services}\n"
        "Rules:\n"
        "- Check availability before offering or booking a time, and only book a time the check returned.\n"
        "- Never book without the caller's full name and phone number.\n"
        "- Cancel only after the caller confirms which appointment to cancel, and move one only after the caller "
        "confirms the new time.\n"
        "- Transfer to a human at once for emergencies, complaints, or when the caller asks for a person.\n"
        "- Tool arguments use YYYY-MM-DD dates, 24-hour HH:MM times and 10-digit phone numbers.\n"
        "- Keep replies short: this is a phone call."
    )
