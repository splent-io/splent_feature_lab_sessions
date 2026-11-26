"""The session page, its live state, the chat, the gateway's question and
the endpoint the machines' agents talk to."""

import hmac
import json

from flask import (
    abort,
    current_app,
    flash,
    jsonify,
    make_response,
    redirect,
    render_template,
    request,
    url_for,
)
from flask_babel import format_decimal, gettext as _
from flask_login import current_user, login_required
from splent_framework.db import db
from splent_framework.decorators.decorators import role_required
from splent_framework.managers.csrf_manager import exempt
from splent_framework.roles import ADMIN_ROLES
from splent_framework.services.service_locator import service_proxy

from splent_io.splent_feature_lab_sessions import lab_sessions_bp
from splent_io.splent_feature_lab_sessions.services import (
    api_key,
    lab_key,
    tunnel_name,
    vscode_allowed,
    incidents,
    is_embedding,
    models_on,
    record_cache,
    record_images,
    record_start_times,
    record_incidents,
    review_incidents,
    resumed_from,
    saved_folder,
    saved_ids,
    shared_folders,
    utcnow,
)

sessions = service_proxy("LabSessionService")

MAX_BODY = 64 * 1024


def _helpers():
    from splent_io.splent_feature_reservations import timeutil
    from splent_io.splent_feature_reservations.forms import ActionForm
    from splent_io.splent_feature_reservations.services import nodes_label

    return {
        "pretty": timeutil.pretty,
        "pretty_range": timeutil.pretty_range,
        "nodes_label": nodes_label,
        "action_form": ActionForm(),
        "is_embedding": is_embedding,
        "decimal": format_decimal,
    }


def _no_store(response):
    response.headers["Cache-Control"] = "no-store"
    return response


def _mine_on_now(reservation_id):
    """The signed-in person's booking ``reservation_id`` if it is on now;
    404 when it is not theirs, the bookings page once it is over."""
    from splent_io.splent_feature_reservations.models import Reservation
    from splent_framework.db import db

    reservation = db.session.get(Reservation, reservation_id)
    if reservation is None or reservation.user_id != current_user.id:
        abort(404)
    now = utcnow()
    if reservation.status != "confirmed" or not (
        reservation.start <= now < reservation.end
    ):
        return reservation, False
    return reservation, True


@lab_sessions_bp.route("/sessions", methods=["GET"])
@login_required
def mine():
    """The person's sessions: the one on now and the ones that are over."""
    now = utcnow()
    rows = sessions.history_of(current_user, now)
    return _no_store(
        make_response(
            render_template(
                "lab_sessions/list.html",
                rows=rows,
                now=now,
                saved=saved_ids(r.id for r in rows),
                saved_folder=saved_folder,
                **_helpers(),
            )
        )
    )


@lab_sessions_bp.route("/sessions/<int:reservation_id>", methods=["GET"])
@login_required
def session(reservation_id):
    reservation, on = _mine_on_now(reservation_id)
    if not on:
        return render_template(
            "lab_sessions/over.html", reservation=reservation, **_helpers()
        ), 410
    return _no_store(
        make_response(
            render_template(
                "lab_sessions/session.html",
                reservation=reservation,
                state=sessions.state_of(reservation),
                api_key=api_key(reservation.id)
                if reservation.mode == "model"
                else None,
                base_url=request.host_url.rstrip("/") + "/v1",
                vscode_url=f"{request.host_url.rstrip('/')}/console/{reservation.id}/"
                f"?token={lab_key(reservation.id)}",
                vscode_tunnels=vscode_allowed(),
                tunnel=tunnel_name(reservation.id),
                resumed=resumed_from(reservation.id),
                shared=shared_folders(reservation),
                local_models=models_on(reservation.node_list[0])
                if reservation.mode != "model" and reservation.node_list
                else [],
                **_helpers(),
            )
        )
    )


@lab_sessions_bp.route("/sessions/<int:reservation_id>/vscode", methods=["POST"])
@login_required
def vscode(reservation_id):
    """Open the session in its owner's desktop VS Code: the agent starts a
    VS Code tunnel in the lab (again, if it was). With ``close``, close it:
    the agent stops it and takes it off their account."""
    from splent_io.splent_feature_reservations.forms import ActionForm

    if not ActionForm().validate_on_submit():
        abort(400)
    reservation, on = _mine_on_now(reservation_id)
    if not on:
        abort(409)
    if request.form.get("close"):
        sessions.close_vscode(reservation)
    elif vscode_allowed():
        sessions.ask_vscode(reservation)
    else:
        abort(404)
    return redirect(
        url_for("lab_sessions.session", reservation_id=reservation.id) + "#vscode"
    )


@lab_sessions_bp.route("/sessions/<int:reservation_id>/continue", methods=["POST"])
@login_required
def resume(reservation_id):
    """Pick up a session that is over: a booking from now, as long as it
    was, that starts with the files kept from it."""
    from splent_io.splent_feature_reservations.forms import ActionForm
    from splent_io.splent_feature_reservations.services import nodes_label

    if not ActionForm().validate_on_submit():
        abort(400)
    old, on = _mine_on_now(reservation_id)
    if on or old.status != "confirmed" or old.start > utcnow():
        abort(409)
    if reservation_id not in saved_ids([reservation_id]):
        abort(404)
    r, errors = sessions.continue_session(old, current_user)
    if r is None:
        for e in errors:
            flash(e, "danger")
        flash(
            _("It could not start now. Pick another time; the files stay in storage."),
            "warning",
        )
        return redirect(url_for("lab_sessions.mine"))
    if r.status != "confirmed":
        flash(
            _(
                "Booking on %(where)s awaiting approval: it starts with the files of session %(num)s once approved.",
                where=nodes_label(r.node_list),
                num=old.id,
            ),
            "warning",
        )
        return redirect(url_for("lab_sessions.mine"))
    return redirect(url_for("lab_sessions.session", reservation_id=r.id))


@lab_sessions_bp.route("/sessions/<int:reservation_id>/state", methods=["GET"])
@login_required
def state(reservation_id):
    reservation, on = _mine_on_now(reservation_id)
    if not on:
        return _no_store(jsonify(over=True))
    return _no_store(jsonify(over=False, **sessions.state_of(reservation)))


@lab_sessions_bp.route("/sessions/<int:reservation_id>/chat", methods=["GET"])
@login_required
def chat(reservation_id):
    reservation, on = _mine_on_now(reservation_id)
    if not on:
        return render_template(
            "lab_sessions/over.html", reservation=reservation, **_helpers()
        ), 410
    if reservation.mode != "model" or is_embedding(reservation.model):
        return redirect(url_for("lab_sessions.session", reservation_id=reservation.id))
    return _no_store(
        make_response(
            render_template(
                "lab_sessions/chat.html",
                reservation=reservation,
                api_key=api_key(reservation.id),
                search=bool(current_app.config.get("LAB_SESSIONS_SEARCH_URL")),
                **_helpers(),
            )
        )
    )


def _chatting(reservation_id):
    """The booking whose chat asked, if it is the signed-in person's, on
    now and a model one; aborts otherwise."""
    reservation, on = _mine_on_now(reservation_id)
    if not on:
        abort(410)
    if reservation.mode != "model":
        abort(404)
    return reservation


def _tool_error(error, status=422):
    return _no_store(jsonify(error=str(error))), status


@lab_sessions_bp.route("/sessions/<int:reservation_id>/chat/search", methods=["POST"])
@login_required
def chat_search(reservation_id):
    from splent_io.splent_feature_lab_sessions import chat_tools

    _chatting(reservation_id)
    base = current_app.config.get("LAB_SESSIONS_SEARCH_URL") or ""
    if not base:
        abort(404)
    body = request.get_json(silent=True) or {}
    query = " ".join(str(body.get("q") or "").split())[:300]
    if not query:
        return _tool_error(_("Nothing to search for."), 400)
    try:
        results = chat_tools.search(base, query, str(body.get("lang") or "")[:10])
    except chat_tools.ToolError as error:
        return _tool_error(error, 502)
    return _no_store(jsonify(query=query, results=results))


@lab_sessions_bp.route("/sessions/<int:reservation_id>/chat/read", methods=["POST"])
@login_required
def chat_read(reservation_id):
    from splent_io.splent_feature_lab_sessions import chat_tools

    _chatting(reservation_id)
    url = str((request.get_json(silent=True) or {}).get("url") or "").strip()[:2000]
    try:
        page = chat_tools.fetch(url, 30_000)
    except chat_tools.ToolError as error:
        return _tool_error(error)
    return _no_store(jsonify(page))


@lab_sessions_bp.route("/sessions/<int:reservation_id>/chat/file", methods=["POST"])
@login_required
def chat_file(reservation_id):
    from splent_io.splent_feature_lab_sessions import chat_tools

    _chatting(reservation_id)
    upload = request.files.get("file")
    if upload is None or not upload.filename:
        return _tool_error(_("No file."), 400)
    try:
        text = chat_tools.file_text(upload.filename, upload.read())
    except chat_tools.ToolError as error:
        return _tool_error(error)
    return _no_store(jsonify(name=upload.filename, text=text))


@lab_sessions_bp.route("/sessions/blocked", methods=["GET"])
def blocked():
    """Where the gateway sends a browser it would not let into a console:
    back to the session page while it starts, the bookings page otherwise."""
    from splent_io.splent_feature_lab_sessions.services import CONSOLE_PATH

    if not current_user.is_authenticated:
        return redirect(url_for("auth.login", next=request.args.get("uri") or None))
    match = CONSOLE_PATH.match(request.args.get("uri") or "")
    if match:
        reservation = sessions.running_of(current_user)
        if reservation is not None and reservation.id == int(match.group(1)):
            return redirect(
                url_for("lab_sessions.session", reservation_id=reservation.id)
            )
    return render_template("lab_sessions/blocked.html"), 403


@lab_sessions_bp.route("/sessions/gate", methods=["GET"])
@exempt
def gate():
    """Asked by the gateway (nginx auth_request) before it forwards a
    request to a machine. The answer's headers say where to and with what."""
    status, upstream, authorization = sessions.gate(
        request.headers.get("X-Original-URI", ""),
        current_user,
        request.headers.get("Authorization", ""),
    )
    response = make_response(
        "", 200 if status == 200 else (401 if status == 401 else 403)
    )
    if status == 200:
        response.headers["X-Gate-Upstream"] = upstream
        response.headers["X-Gate-Authorization"] = authorization
    else:
        response.headers["X-Gate-Reason"] = {
            401: "auth",
            403: "forbidden",
            409: "starting",
        }.get(status, "none")
    return _no_store(response)


def _agent_allowed():
    token = current_app.config.get("NODE_MONITOR_TOKEN") or ""
    if not token:
        return jsonify(error="sessions are off"), 503
    scheme, _, value = request.headers.get("Authorization", "").partition(" ")
    if scheme.lower() != "bearer" or not hmac.compare_digest(
        value.strip().encode(), token.encode()
    ):
        return jsonify(error="bad token"), 401
    return None


@lab_sessions_bp.route("/sessions/api/node/<int:node>", methods=["GET", "POST"])
@exempt
def agent(node):
    """The agent of machine ``node``: POST what runs ({"sessions": [...]}),
    get back what should run. Same token as the readings (node_monitor)."""
    refused = _agent_allowed()
    if refused:
        return refused
    if request.method == "POST":
        if (request.content_length or 0) > MAX_BODY:
            return jsonify(error="too large"), 413
        raw = request.get_data(cache=False)
        if len(raw) > MAX_BODY:
            return jsonify(error="too large"), 413
        try:
            payload = json.loads(raw or b"{}")
        except ValueError:
            return jsonify(error="bad json"), 400
        sessions.record(
            node, payload.get("sessions") if isinstance(payload, dict) else None
        )
        try:
            sessions.notify(node)
        except Exception:
            db.session.rollback()
            current_app.logger.exception("could not tell the owners on %s", node)
        if isinstance(payload, dict) and "cached" in payload:
            record_cache(node, payload.get("cached"), payload.get("sizes"))
        if isinstance(payload, dict) and "images" in payload:
            record_images(node, payload.get("images"))
        if isinstance(payload, dict) and "start_times" in payload:
            record_start_times(
                node,
                payload.get("start_times"),
                payload.get("first_starts"),
                payload.get("sizes"),
            )
        if isinstance(payload, dict) and payload.get("saved"):
            sessions.record_saved(node, payload.get("saved"))
        if isinstance(payload, dict) and payload.get("problems"):
            record_incidents(node, payload.get("problems"))
    return _no_store(jsonify(sessions=sessions.wanted(node)))


# -- admin -------------------------------------------------------------------


@lab_sessions_bp.route("/sessions/admin/incidents", methods=["GET"])
@role_required(*ADMIN_ROLES)
def admin_incidents():
    """What went wrong on the machines, newest first."""
    return render_template(
        "lab_sessions/admin_incidents.html", incidents=incidents(), **_helpers()
    )


@lab_sessions_bp.route("/sessions/admin/usage", methods=["GET"])
@role_required(*ADMIN_ROLES)
def admin_usage():
    """Who used the machines, for what, how busy they were and what was
    booked and left unused."""
    from flask_babel import format_decimal

    from splent_io.splent_feature_reservations import timeutil

    from splent_io.splent_feature_lab_sessions.usage import PERIODS, usage

    days = request.args.get("days", type=int)
    days = days if days in PERIODS else 30
    return render_template(
        "lab_sessions/admin_usage.html",
        u=usage(days),
        periods=PERIODS,
        pretty_day=timeutil.pretty_day,
        hours=lambda h: format_decimal(round(h, 1), format="#,##0.0"),
        week_label=lambda d: "%s %s" % (d.day, _(timeutil.MONTHS[d.month - 1])),
        **_helpers(),
    )


@lab_sessions_bp.route("/sessions/admin/incidents/reviewed", methods=["POST"])
@role_required(*ADMIN_ROLES)
def admin_incidents_reviewed():
    from splent_io.splent_feature_reservations.forms import ActionForm

    if not ActionForm().validate_on_submit():
        abort(400)
    review_incidents()
    return redirect(url_for("lab_sessions.admin_incidents"))
