"""The way into a session from anywhere in the portal: a chip in the header
while the person has one on, and the «Open session» button the bookings
table draws through ``row_entry``. And the images a machine runs sessions
with, for its technical sheet (``node_monitor.machine.specs``)."""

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


def _image_label(kind) -> str:
    """How the technical sheet names each image an agent reports."""
    return {
        "lab": "JupyterLab",
        "vllm": "vLLM",
        "vllm_next": _("vLLM for newer models"),
        "llama": "llama.cpp",
    }.get(kind, kind)


def machine_images(node):
    """``<dt>``/``<dd>`` rows with the images ``node`` runs sessions with."""
    if not _signed_in():
        return ""
    from splent_io.splent_feature_lab_sessions.services import images_of, runtimes_of

    images = images_of(node)
    runtimes = runtimes_of(node)
    if runtimes:
        # The model servers with the version each image says it is.
        from splent_io.splent_feature_lab_sessions.agent import modelspec

        rows = [(_image_label(i.kind), i.image) for i in images if i.kind == "lab"]
        rows += [(modelspec.label_of(r), r["image"]) for r in runtimes]
    else:
        rows = [(_image_label(i.kind), i.image) for i in images]
    if not rows:
        return ""
    return render_template("lab_sessions/_machine_images.html", rows=rows)
