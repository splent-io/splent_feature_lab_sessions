"""Usage: what the machines were booked for over the last days.

Only confirmed bookings count, and only the part inside the period (and
before now). A booking that is over and nobody went into (no console, no
API call, no chat) is unused. A machine is busy while at least one booking
holds it, whatever share of it.
"""

from collections import defaultdict
from datetime import timedelta

from splent_framework.db import db

PERIODS = (7, 30, 90)


def usage(days: int, now=None) -> dict:
    from splent_io.splent_feature_reservations import timeutil
    from splent_io.splent_feature_reservations.models import (
        CODE_LABEL,
        CONFIRMED,
        MODE_MODEL,
        Reservation,
    )
    from splent_io.splent_feature_reservations.services import node_names

    from splent_io.splent_feature_lab_sessions.models import LabSession
    from splent_io.splent_feature_lab_sessions.services import utcnow

    now = now or utcnow()
    since = now - timedelta(days=days)
    bookings = (
        Reservation.query.filter(
            Reservation.status == CONFIRMED,
            Reservation.start < now,
            Reservation.end > since,
        )
        .order_by(Reservation.start, Reservation.id)
        .all()
    )
    used = dict(
        db.session.query(LabSession.reservation_id, LabSession.used_at)
        .filter(LabSession.reservation_id.in_([r.id for r in bookings] or [0]))
        .all()
    )

    people, models, unused = {}, {}, []
    busy = defaultdict(list)
    for r in bookings:
        start, end = max(r.start, since), min(r.end, now)
        hours = (end - start).total_seconds() / 3600
        what = r.model if r.mode == MODE_MODEL else CODE_LABEL
        who = r.user.email if r.user is not None else "—"
        idle = r.end <= now and used.get(r.id) is None

        person = people.setdefault(
            r.user_id,
            {"who": who, "sessions": 0, "hours": 0.0, "unused": 0, "last": r.start},
        )
        person["sessions"] += 1
        person["hours"] += hours
        person["unused"] += idle
        person["last"] = max(person["last"], r.start)

        model = models.setdefault(
            what.lower(), {"what": what, "sessions": 0, "hours": 0.0, "people": set()}
        )
        model["sessions"] += 1
        model["hours"] += hours
        model["people"].add(r.user_id)

        for node in r.node_list:
            busy[node].append((start, end))
        if idle:
            unused.append({"booking": r, "who": who, "what": what, "hours": r.hours})

    names = node_names()
    weeks = []
    monday = timeutil.monday_of(timeutil.to_local(since).date())
    while True:
        week_start = timeutil.day_bounds(monday)[0]
        if week_start >= now:
            break
        week_end = timeutil.day_bounds(monday + timedelta(days=7))[0]
        a, b = max(week_start, since), min(week_end, now)
        span = (b - a).total_seconds()
        if span > 0:
            weeks.append(
                {
                    "monday": monday,
                    "busy": [
                        round(100 * _covered(busy[n], a, b) / span, 1)
                        for n in range(1, len(names) + 1)
                    ],
                }
            )
        monday += timedelta(days=7)

    for model in models.values():
        model["people"] = len(model["people"])
    return {
        "days": days,
        "people": sorted(people.values(), key=lambda p: -p["hours"]),
        "models": sorted(models.values(), key=lambda m: -m["hours"]),
        "nodes": names,
        "weeks": weeks[::-1],
        "unused": unused[::-1],
    }


def _covered(spans, a, b) -> float:
    """Seconds of [a, b) inside at least one of the spans."""
    total, reach = 0.0, a
    for start, end in sorted(spans):
        start, end = max(start, reach), min(end, b)
        if end > start:
            total += (end - start).total_seconds()
            reach = end
    return total
