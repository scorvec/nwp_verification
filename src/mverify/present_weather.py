"""What fell at an airport at a given time, from all its METAR and SPECI reports around it: their present
weather and their remarks.

An hourly report says what falls some minutes before the hour a forecast is for. The rules:

- the last report before the time says what is falling;
- remarks of later reports say to the minute what began and ended in between (RAE48SNB52);
- precipitation of a type the station could not tell (UP) takes the type from an ice accretion group of the
  remarks (I1003: freezing rain), else from the one type that reports or remarks within AROUND of the time
  name, else it is WINTRY where the air is at COLD or below, and unknown in warmer air;
- freezing rain or ice pellets an observer adds in the remarks count with what the report itself has;
- rain in air below freezing while the freezing-rain sensor is out (FZRANO) is WINTRY too;
- no weather from a station whose weather sensor is out (PWINO), or that has none (AO1), is unknown, not dry.

``read`` each report, then ask ``falling`` for the type at a time. Score a forecast only where the answer is not
UNKNOWN, and count WINTRY as a hit for any frozen or freezing type or leave it out: it says that something
wintry fell, not what.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

NONE, RAIN, SNOW, FREEZING, PELLETS, MIXED, WINTRY, UNKNOWN = 0, 1, 2, 3, 4, 5, 6, 9
LABELS = {NONE: "none", RAIN: "rain", SNOW: "snow", FREEZING: "freezing rain", PELLETS: "ice pellets",
          MIXED: "rain and snow", WINTRY: "wintry, type unknown", UNKNOWN: "unknown"}
AROUND = 1800  # s
COLD, FROST = 276.15, 273.15  # K
KIND = "DZ|RA|SN|SG|PL|PE|GS|GR|UP"
FALLING = re.compile(rf"^[-+]?(?:TS|SH|FZ)*((?:{KIND})+)$")
TIMED = re.compile(rf"([-+]?(?:TS|SH|FZ|{KIND})*(?:{KIND}))((?:[BE](?:\d{{4}}|\d{{2}}))+)")
CHANGE = re.compile(r"([BE])(\d{4}|\d{2})")
ACCRETION = re.compile(r"^I[136]\d{3}$")
SNOWS, ICES, LIQUIDS = {"SN", "SG"}, {"PL", "PE"}, {"RA", "DZ"}


def kinds_of(token: str) -> set[str]:
    """What a group of present weather has falling at the station: two-letter types, FZ before those that freeze.
    Weather in the vicinity (VC), recent (RE) or blown up from the ground (BL, DR) is none."""
    m = FALLING.match(token)
    if not m:
        return set()
    freeze = "FZ" in token
    return {"FZ" + k if freeze and k in LIQUIDS | {"UP"} else k for k in re.findall("..", m[1])}


def code(kinds: set[str]) -> int:
    """The one type a set of two-letter types is scored as: freezing before pellets before snow and rain."""
    if any(k.startswith("FZ") for k in kinds):
        return FREEZING
    if kinds & ICES:
        return PELLETS
    snow, rain = bool(kinds & SNOWS), bool(kinds & LIQUIDS)
    if "UP" in kinds and not snow:
        return UNKNOWN
    return MIXED if snow and rain else SNOW if snow else RAIN if rain else NONE


@dataclass
class Report:
    """A report at a time (s): what falls, what its remarks say began (True) or ended when, the types they name
    besides, and what they say of the station."""

    time: float
    falling: set
    kelvin: float
    changes: list = field(default_factory=list)
    named: set = field(default_factory=set)
    accretion: bool = False
    blind: bool = False  # to all weather
    unfrozen: bool = False  # blind to freezing rain


def read(time: float, weather: str, raw: str, kelvin: float) -> Report:
    """A report from its time (s since 1970, UTC), present weather groups, full text and temperature (K)."""
    out = Report(time, set().union(*map(kinds_of, weather.upper().split())), kelvin)
    remarks = raw.upper().rstrip("=$ ").partition(" RMK ")[2].split()
    for token, before in zip(remarks, ["", *remarks]):
        out.accretion |= bool(ACCRETION.match(token))
        out.blind |= token in ("PWINO", "AO1", "A01")
        out.unfrozen |= token == "FZRANO"
        spells = list(TIMED.finditer(token))
        if spells and "".join(m[0] for m in spells) == token:
            for m in spells:
                for sign, digits in CHANGE.findall(m[2]):
                    out.changes += [(clock(time, digits), sign == "B", k) for k in kinds_of(m[1])]
        elif before != "NO":
            out.named |= kinds_of(token)
    out.changes.sort(key=lambda c: c[0])
    return out


def clock(time: float, digits: str) -> float:
    """The last time before a report that its minute, or hour and minute, stands for."""
    span = 3600 if len(digits) == 2 else 86400
    at = 60 * int(digits) if len(digits) == 2 else 3600 * int(digits[:2]) + 60 * int(digits[2:])
    return time - (time - at) % span


def falling(reports: list[Report], when: float) -> tuple[int, float, str]:
    """The type at a time, the temperature (K) then and what told it: report, remarks, accretion, nearby, cold, or
    sensor where the station could not have told; unknown without a report within AROUND."""
    near = sorted((r for r in reports if abs(r.time - when) <= AROUND), key=lambda r: r.time)
    if not near:
        return UNKNOWN, float("nan"), "sensor"
    past = [r for r in near if r.time <= when]
    now = past[-1] if past else near[0]
    kinds, told = set(now.falling), "report"
    if past:  # forward from the last report
        steps = [c for r in reports if r.time > now.time for c in r.changes if now.time < c[0] <= when]
        steps = sorted(steps, key=lambda c: c[0])
    else:  # back from the first
        steps = [(t, not began, k) for t, began, k in reversed(now.changes) if t > when]
    for _, there, k in steps:
        if (k in kinds) != there:
            kinds, told = kinds ^ {k}, "remarks"
    extra = {k for k in now.named if k in ICES or k.startswith("FZ")}
    if kinds and extra - kinds:
        kinds, told = kinds | extra, "remarks"
    got = code(kinds)
    if got == NONE and now.blind:
        return UNKNOWN, now.kelvin, "sensor"
    doubtful = got == RAIN and now.unfrozen and now.kelvin < FROST
    if got != UNKNOWN and not doubtful:
        return got, now.kelvin, told
    if any(r.accretion for r in reports if now.time <= r.time <= when + 3600):
        return FREEZING, now.kelvin, "accretion"
    if got == UNKNOWN:
        others = [r.falling | r.named for r in near]
        others += [{k} for r in reports for t, _, k in r.changes if abs(t - when) <= AROUND]
        types = {code(ks - {"UP"}) for ks in others} - {NONE}
        if len(types) == 1:
            return types.pop(), now.kelvin, "nearby"
    return (WINTRY if now.kelvin <= COLD else UNKNOWN), now.kelvin, "cold" if now.kelvin <= COLD else "sensor"
