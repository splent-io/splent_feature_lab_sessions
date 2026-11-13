"""The way into a session from anywhere in the portal: a chip in the header
while the person has one on, and the «Open session» button the bookings
table draws through ``row_entry``."""

from flask import render_template, url_for
from flask_babel import gettext as _
from flask_login import current_user

from splent_io.splent_feature_lab_sessions.services import LabSessionService, utcnow


def _signed_in() -> bool:
    return bool(current_user and current_user.is_authenticated)


def navbar_chip():
    if not _signed_in():
        return ""
    reservation = LabSessionService().running_of(current_user)
    if reservation is None:
        return ""
    from splent_io.splent_feature_reservations import timeutil

    return render_template(
        "lab_sessions/_chip.html", reservation=reservation, pretty=timeutil.pretty
    )


def row_entry(reservation):
    """{url, label} for a booking of the signed-in person that is on now."""
    if not _signed_in() or reservation.user_id != current_user.id:
        return None
    now = utcnow()
    if reservation.status != "confirmed" or not (
        reservation.start <= now < reservation.end
    ):
        return None
    return {
        "url": url_for("lab_sessions.session", reservation_id=reservation.id),
        "label": _("Open session"),
    }
