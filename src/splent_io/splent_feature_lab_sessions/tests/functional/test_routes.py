"""Sessions: what the agents are told, what they report, the gate the
gateway asks and the pages the owner sees."""

from datetime import datetime, timedelta, timezone

import pytest

from splent_framework.db import db
from splent_framework.helpers.test_helpers_auth import login, logout
from splent_io.splent_feature_auth.models import User
from splent_io.splent_feature_lab_sessions.services import (
    api_key,
    booking_of_key,
    booking_of_lab_key,
    console_token,
    lab_key,
    ports,
)
from splent_io.splent_feature_reservations.models import (
    CANCELLED,
    CONFIRMED,
    Reservation,
)

TOKEN = "agent-token-for-tests"


@pytest.fixture(autouse=True)
def two_sparks(test_app, monkeypatch):
    for key, value in {
        "RESERVATIONS_NODES": "Spark 1,Spark 2",
        "RESERVATIONS_NODE_MEMORY_GB": 110,
        "NODE_MONITOR_TOKEN": TOKEN,
        "LAB_SESSIONS_NODE_ADDRESSES": "10.200.0.11,10.200.0.12",
        "LAB_SESSIONS_MACHINE_GB": "128",
    }.items():
        monkeypatch.setitem(test_app.config, key, value)


@pytest.fixture
def spanish(test_app, monkeypatch):
    """The pages in Spanish, as the product that serves them has them: the
    framework's default is English and it does not go by Accept-Language
    unless the product says so, and the neutral app the release gate runs
    the tests in when the product is not here has the default."""
    monkeypatch.setitem(test_app.config, "BABEL_DEFAULT_LOCALE", "es")


def _now():
    return datetime.now(timezone.utc).replace(tzinfo=None, microsecond=0)


def _user(client, email):
    with client.application.app_context():
        user = User(email=email, active=True, role="user")
        user.set_password("test1234")
        db.session.add(user)
        db.session.commit()
        return user.id


def _booking(
    client,
    user_id,
    *,
    mode="model",
    nodes="1",
    gb=40,
    starts=-1,
    hours=3,
    status=CONFIRMED,
):
    with client.application.app_context():
        start = _now() + timedelta(hours=starts)
        r = Reservation(
            user_id=user_id,
            model="Qwen/Qwen3-8B" if mode == "model" else "PyTorch",
            memory_gb=gb,
            mode=mode,
            nodes=nodes,
            start=start,
            end=start + timedelta(hours=hours),
            status=status,
        )
        db.session.add(r)
        db.session.commit()
        return r.id


def _agent(client, node, sessions=None, token=TOKEN):
    headers = {"Authorization": f"Bearer {token}"}
    if sessions is None:
        return client.get(f"/sessions/api/node/{node}", headers=headers)
    return client.post(
        f"/sessions/api/node/{node}", json={"sessions": sessions}, headers=headers
    )


def _gate(client, uri, authorization=None):
    headers = {"X-Original-URI": uri}
    if authorization:
        headers["Authorization"] = authorization
    return client.get("/sessions/gate", headers=headers)


def _ready(client, rid, node=1, model="ready", console="ready"):
    return _agent(client, node, [{"id": rid, "model": model, "console": console}])


# -- the agents -------------------------------------------------------------


def test_the_agent_needs_the_token(test_client):
    assert test_client.get("/sessions/api/node/1").status_code == 401
    assert _agent(test_client, 1, token="wrong").status_code == 401


def test_sessions_are_off_without_a_token(test_client, test_app, monkeypatch):
    monkeypatch.setitem(test_app.config, "NODE_MONITOR_TOKEN", "")
    assert _agent(test_client, 1).status_code == 503


def test_a_booking_on_now_runs_on_its_first_machine(test_client):
    ana = _user(test_client, "ana@us.es")
    rid = _booking(test_client, ana, nodes="2,1", gb=64)
    _booking(test_client, ana, starts=2)  # not yet
    _booking(test_client, ana, status=CANCELLED)

    assert _agent(test_client, 1).get_json()["sessions"] == []
    [session] = _agent(test_client, 2).get_json()["sessions"]
    model_port, console_port = ports(rid)
    assert session["id"] == rid and session["model"] == "Qwen/Qwen3-8B"
    assert (
        session["model_port"] == model_port and session["console_port"] == console_port
    )
    assert session["user"] == "ana" and session["uid"] is None
    assert session["gpu_share"] == round(32 / 128, 3)
    with test_client.application.app_context():
        assert session["api_key"] == api_key(rid)
        assert session["console_token"] == console_token(rid)
    assert session["until"].endswith("Z")


def test_code_on_the_gpu_runs_no_model(test_client):
    ana = _user(test_client, "ana@us.es")
    _booking(test_client, ana, mode="code")
    [session] = _agent(test_client, 1).get_json()["sessions"]
    assert session["model"] is None and session["api_key"] is None
    assert session["model_port"] is None and session["console_port"]


def test_what_the_agent_reports_is_what_the_session_page_shows(test_client):
    ana = _user(test_client, "ana@us.es")
    rid = _booking(test_client, ana)
    login(test_client, "ana@us.es", "test1234")
    assert test_client.get(f"/sessions/{rid}/state").get_json()["model"] == "starting"

    _agent(
        test_client,
        1,
        [
            {
                "id": rid,
                "model": "starting",
                "console": "ready",
                "detail": "Loading weights\x07 50%",
                "progress": 140,
                "eta": "95",
            }
        ],
    )
    state = test_client.get(f"/sessions/{rid}/state").get_json()
    # What helpers of other features add depends on the product.
    assert isinstance(state.pop("helpers"), dict)
    assert state == {
        "over": False,
        "model": "starting",
        "console": "ready",
        "detail": "Loading weights 50%",
        "progress": 99,
        "eta": 95,
        "seen": True,
        "used_gb": None,
    }

    _ready(test_client, rid)
    assert test_client.get(f"/sessions/{rid}/state").get_json()["model"] == "ready"


def test_reports_about_other_machines_or_bookings_are_ignored(test_client):
    ana = _user(test_client, "ana@us.es")
    rid = _booking(test_client, ana, nodes="1")
    _agent(
        test_client,
        2,
        [
            {"id": rid, "model": "ready", "console": "ready"},
            {"id": 999, "console": "ready"},
            "rubbish",
        ],
    )
    login(test_client, "ana@us.es", "test1234")
    assert test_client.get(f"/sessions/{rid}/state").get_json()["seen"] is False


def test_the_agent_gets_a_bad_body_refused(test_client):
    r = test_client.post(
        "/sessions/api/node/1",
        data="{not json",
        headers={"Authorization": f"Bearer {TOKEN}"},
    )
    assert r.status_code == 400


# -- the gate ---------------------------------------------------------------


def test_the_console_is_its_owners_only_and_only_once_ready(test_client):
    ana = _user(test_client, "ana@us.es")
    _user(test_client, "bea@us.es")
    rid = _booking(test_client, ana, mode="code")
    uri = f"/console/{rid}/lab?reset"

    assert _gate(test_client, uri).status_code == 401

    login(test_client, "bea@us.es", "test1234")
    assert _gate(test_client, uri).status_code == 403
    test_client.get("/logout")

    login(test_client, "ana@us.es", "test1234")
    starting = _gate(test_client, uri)
    assert (
        starting.status_code == 403 and starting.headers["X-Gate-Reason"] == "starting"
    )

    _ready(test_client, rid, model=None)
    ok = _gate(test_client, uri)
    assert ok.status_code == 200
    assert ok.headers["X-Gate-Upstream"] == f"10.200.0.11:{ports(rid)[1]}"
    with test_client.application.app_context():
        assert ok.headers["X-Gate-Authorization"] == f"token {console_token(rid)}"
    assert ok.headers["Cache-Control"] == "no-store"


def test_the_console_closes_when_the_booking_ends(test_client):
    ana = _user(test_client, "ana@us.es")
    rid = _booking(test_client, ana, mode="code")
    _ready(test_client, rid, model=None)
    login(test_client, "ana@us.es", "test1234")
    assert _gate(test_client, f"/console/{rid}/").status_code == 200
    with test_client.application.app_context():
        r = db.session.get(Reservation, rid)
        r.end = _now() - timedelta(minutes=1)
        db.session.commit()
    assert _gate(test_client, f"/console/{rid}/").status_code == 403
    assert _agent(test_client, 1).get_json()["sessions"] == []


def test_the_console_opens_with_its_key_from_outside_the_browser(test_client):
    ana = _user(test_client, "ana@us.es")
    rid = _booking(test_client, ana, mode="code")
    other = _booking(test_client, ana, mode="code", nodes="2")
    with test_client.application.app_context():
        key, theirs, model_key = lab_key(rid), lab_key(other), api_key(rid)
        secret = console_token(rid)
    api = f"/console/{rid}/api/kernels"
    channels = f"/console/{rid}/api/kernels/k1/channels?session_id=s1&token={key}"

    starting = _gate(test_client, api, f"token {key}")
    assert starting.status_code == 403
    assert starting.headers["X-Gate-Reason"] == "starting"

    _ready(test_client, rid, model=None)
    # Nobody signed in: the key alone, in the header (HTTP) or the query
    # (websockets), as VS Code's Jupyter extension sends it.
    for ok in (_gate(test_client, api, f"token {key}"), _gate(test_client, channels)):
        assert ok.status_code == 200
        assert ok.headers["X-Gate-Upstream"] == f"10.200.0.11:{ports(rid)[1]}"
        assert ok.headers["X-Gate-Authorization"] == f"token {secret}"
    # Another booking's key, the model's key or a made-up one: no.
    for wrong in (theirs, model_key, f"spark-lab-{rid}-{'0' * 40}", "x"):
        assert _gate(test_client, api, f"token {wrong}").status_code == 401
        assert _gate(test_client, f"{api}?token={wrong}").status_code == 401
    # A console key opens no model.
    assert _gate(test_client, "/v1/models", f"Bearer {key}").status_code == 401


def test_the_owners_jupyterlab_opens_with_the_token_its_page_carries(test_client):
    # JupyterLab puts the console's token in its page and sends it on every
    # API call ("Authorization: token ..."). That is not a console key: the
    # owner's session still opens the console, and nobody else's does.
    ana = _user(test_client, "ana@us.es")
    _user(test_client, "bea@us.es")
    rid = _booking(test_client, ana, mode="code")
    _ready(test_client, rid, model=None)
    with test_client.application.app_context():
        secret = console_token(rid)
    api = f"/console/{rid}/api/kernels"
    for sent in (f"token {secret}", "token x", f"Bearer {secret}"):
        assert _gate(test_client, api, sent).status_code == 401

    login(test_client, "ana@us.es", "test1234")
    for sent in (f"token {secret}", "token x", f"Bearer {secret}"):
        ok = _gate(test_client, api, sent)
        assert ok.status_code == 200
        assert ok.headers["X-Gate-Upstream"] == f"10.200.0.11:{ports(rid)[1]}"
        assert ok.headers["X-Gate-Authorization"] == f"token {secret}"
    assert _gate(test_client, f"{api}?token={secret}").status_code == 200
    test_client.get("/logout")

    login(test_client, "bea@us.es", "test1234")
    assert _gate(test_client, api, f"token {secret}").status_code == 403


def test_a_console_key_stops_working_when_its_booking_ends(test_client):
    ana = _user(test_client, "ana@us.es")
    rid = _booking(test_client, ana)
    _ready(test_client, rid)
    with test_client.application.app_context():
        key = lab_key(rid)
    assert _gate(test_client, f"/console/{rid}/api", f"token {key}").status_code == 200
    with test_client.application.app_context():
        r = db.session.get(Reservation, rid)
        r.end = _now() - timedelta(minutes=1)
        db.session.commit()
    assert _gate(test_client, f"/console/{rid}/api", f"token {key}").status_code == 403


def test_the_api_takes_the_bookings_key_and_nothing_else(test_client):
    ana = _user(test_client, "ana@us.es")
    rid = _booking(test_client, ana)
    with test_client.application.app_context():
        key = api_key(rid)
    assert _gate(test_client, "/v1/models").status_code == 401
    assert (
        _gate(
            test_client, "/v1/models", f"Bearer sk-spark-{rid}-{'0' * 40}"
        ).status_code
        == 401
    )
    assert (
        _gate(test_client, "/v1/models", f"Bearer {key}").headers["X-Gate-Reason"]
        == "starting"
    )

    _ready(test_client, rid)
    ok = _gate(test_client, "/v1/chat/completions", f"Bearer {key}")
    assert ok.status_code == 200
    assert ok.headers["X-Gate-Upstream"] == f"10.200.0.11:{ports(rid)[0]}"
    assert ok.headers["X-Gate-Authorization"] == f"Bearer {key}"


def test_a_key_stops_working_when_its_booking_is_cancelled(test_client):
    ana = _user(test_client, "ana@us.es")
    rid = _booking(test_client, ana)
    _ready(test_client, rid)
    with test_client.application.app_context():
        key = api_key(rid)
        db.session.get(Reservation, rid).status = CANCELLED
        db.session.commit()
    assert _gate(test_client, "/v1/models", f"Bearer {key}").status_code == 403


def test_the_gate_opens_nothing_else(test_client):
    ana = _user(test_client, "ana@us.es")
    login(test_client, "ana@us.es", "test1234")
    _booking(test_client, ana)
    assert _gate(test_client, "/admin").status_code == 403
    assert _gate(test_client, "").status_code == 403


def test_keys_are_tied_to_their_booking(test_client):
    with test_client.application.app_context():
        assert booking_of_lab_key(lab_key(7)) == 7
        assert booking_of_lab_key(api_key(7)) is None
        assert booking_of_key(lab_key(7)) is None
        assert booking_of_key(api_key(7)) == 7
        assert booking_of_key(api_key(7).replace("sk-spark-7-", "sk-spark-8-")) is None
        assert booking_of_key("sk-other") is None
        assert console_token(7) != console_token(8)


# -- the pages --------------------------------------------------------------


def test_the_session_page_has_the_way_in(test_client):
    ana = _user(test_client, "ana@us.es")
    rid = _booking(test_client, ana)
    login(test_client, "ana@us.es", "test1234")
    html = test_client.get(f"/sessions/{rid}").get_data(as_text=True)
    with test_client.application.app_context():
        assert api_key(rid) in html
        assert f"/console/{rid}/?token={lab_key(rid)}" in html
    assert f"/console/{rid}/" in html and f"/sessions/{rid}/chat" in html
    assert f'href="/sessions/{rid}"' in test_client.get("/sessions").get_data(
        as_text=True
    )
    assert test_client.get(f"/sessions/{rid}/chat").status_code == 200


@pytest.fixture
def no_connect_hooks(monkeypatch):
    """Nothing of other features in «From your computer»."""
    from splent_framework.hooks import template_hooks

    monkeypatch.setitem(template_hooks._hooks, "lab_sessions.session.connect", [])


def test_a_gpu_session_page_has_the_client_address(test_client, no_connect_hooks):
    ana = _user(test_client, "ana@us.es")
    rid = _booking(test_client, ana, mode="code")
    login(test_client, "ana@us.es", "test1234")
    html = test_client.get(f"/sessions/{rid}").get_data(as_text=True)
    with test_client.application.app_context():
        assert f"/console/{rid}/?token={lab_key(rid)}" in html
        assert api_key(rid) not in html
    assert 'id="connect"' in html and "data-ls-copy" in html


def test_the_connect_card_reads_in_spanish(test_client, spanish, no_connect_hooks):
    ana = _user(test_client, "ana@us.es")
    rid = _booking(test_client, ana, mode="code")
    login(test_client, "ana@us.es", "test1234")
    html = test_client.get(f"/sessions/{rid}").get_data(as_text=True)
    assert "Desde tu ordenador" in html
    assert "Un cliente Jupyter de tu ordenador" in html
    assert "<label>Dirección del servidor</label>" in html
    assert "data-ls-copy" in html and ">Copiar</button>" in html


def test_another_feature_says_how_to_connect(test_client, monkeypatch):
    from splent_framework.hooks import template_hooks
    from splent_framework.hooks.template_hooks import register_template_hook

    monkeypatch.setitem(template_hooks._hooks, "lab_sessions.session.connect", [])
    seen = []

    def card(reservation, state):
        seen.append((reservation.id, state["console"]))
        return '<p id="from-a-client">Our client</p>'

    register_template_hook("lab_sessions.session.connect", card)
    ana = _user(test_client, "ana@us.es")
    rid = _booking(test_client, ana, mode="code")
    login(test_client, "ana@us.es", "test1234")
    html = test_client.get(f"/sessions/{rid}").get_data(as_text=True)
    assert '<p id="from-a-client">Our client</p>' in html
    assert "A Jupyter client on your computer" not in html
    assert seen == [(rid, "starting")]
    # The address stays, after what the feature says.
    assert html.index("from-a-client") < html.index("data-ls-copy-text")


def test_nobody_sees_someone_elses_session(test_client):
    ana = _user(test_client, "ana@us.es")
    _user(test_client, "bea@us.es")
    rid = _booking(test_client, ana)
    login(test_client, "bea@us.es", "test1234")
    assert test_client.get(f"/sessions/{rid}").status_code == 404
    assert test_client.get(f"/sessions/{rid}/state").status_code == 404


def test_a_finished_booking_says_so(test_client):
    ana = _user(test_client, "ana@us.es")
    rid = _booking(test_client, ana, starts=-4, hours=1)
    login(test_client, "ana@us.es", "test1234")
    assert test_client.get(f"/sessions/{rid}").status_code == 410
    assert test_client.get(f"/sessions/{rid}/state").get_json() == {"over": True}
    html = test_client.get(f"/sessions/{rid}").get_data(as_text=True)
    assert 'href="/sessions"' in html and "/my-bookings" in html


def test_sessions_has_its_place_in_the_menu(test_client):
    _user(test_client, "ana@us.es")
    login(test_client, "ana@us.es", "test1234")
    html = test_client.get("/my-bookings").get_data(as_text=True)
    assert 'href="/sessions"' in html


def test_code_bookings_have_no_chat(test_client):
    ana = _user(test_client, "ana@us.es")
    rid = _booking(test_client, ana, mode="code")
    login(test_client, "ana@us.es", "test1234")
    html = test_client.get(f"/sessions/{rid}").get_data(as_text=True)
    assert "sk-spark-" not in html
    assert (
        test_client.get(f"/sessions/{rid}/chat")
        .headers["Location"]
        .endswith(f"/sessions/{rid}")
    )


def test_embedding_models_show_the_embeddings_api_and_no_chat(test_client):
    ana = _user(test_client, "ana@us.es")
    rid = _booking(test_client, ana)
    with test_client.application.app_context():
        db.session.get(Reservation, rid).model = "Qwen/Qwen3-Embedding-8B"
        db.session.commit()
    login(test_client, "ana@us.es", "test1234")
    html = test_client.get(f"/sessions/{rid}").get_data(as_text=True)
    assert "/embeddings" in html and "client.embeddings.create" in html
    assert f"/sessions/{rid}/chat" not in html and "/chat/completions" not in html
    assert (
        test_client.get(f"/sessions/{rid}/chat")
        .headers["Location"]
        .endswith(f"/sessions/{rid}")
    )


def test_a_refused_console_goes_back_to_where_it_makes_sense(test_client):
    ana = _user(test_client, "ana@us.es")
    rid = _booking(test_client, ana, mode="code")
    out = test_client.get(f"/sessions/blocked?uri=/console/{rid}/lab")
    assert out.status_code == 302 and "/login" in out.headers["Location"]
    login(test_client, "ana@us.es", "test1234")
    back = test_client.get(f"/sessions/blocked?uri=/console/{rid}/lab")
    assert back.headers["Location"].endswith(f"/sessions/{rid}")
    assert test_client.get("/sessions/blocked?uri=/console/99999/").status_code == 403


def test_the_bookings_table_and_the_header_lead_to_the_session(test_client):
    ana = _user(test_client, "ana@us.es")
    rid = _booking(test_client, ana)
    login(test_client, "ana@us.es", "test1234")
    html = test_client.get("/my-bookings").get_data(as_text=True)
    assert html.count(f'href="/sessions/{rid}"') >= 2


def test_sessions_lists_the_one_on_now_and_the_ones_that_are_over(test_client, spanish):
    ana = _user(test_client, "ana@us.es")
    bea = _user(test_client, "bea@us.es")
    on = _booking(test_client, ana)
    over = _booking(test_client, ana, mode="code", starts=-30, hours=2)
    _booking(test_client, ana, starts=-50, hours=1, status=CANCELLED)
    _booking(test_client, ana, starts=5)
    _booking(test_client, bea)
    login(test_client, "ana@us.es", "test1234")
    html = test_client.get("/sessions").get_data(as_text=True)
    assert html.count("<tr>") == 3  # the header, the one on now, the one over
    assert f'href="/sessions/{on}"' in html and f"/sessions/{over}" not in html
    assert "En curso" in html and "Terminada" in html
    assert "/book?mode=code" in html  # book the one that is over again
    assert html.index(f"/sessions/{on}") < html.index("/book?mode=code")


def test_sessions_with_none_yet_says_how_to_get_one(test_client):
    _user(test_client, "ana@us.es")
    login(test_client, "ana@us.es", "test1234")
    html = test_client.get("/sessions").get_data(as_text=True)
    assert "/book" in html and "/my-bookings" in html and "<table" not in html


def test_a_session_can_be_ended_from_its_page(test_client):
    ana = _user(test_client, "ana@us.es")
    rid = _booking(test_client, ana)
    login(test_client, "ana@us.es", "test1234")
    html = test_client.get(f"/sessions/{rid}").get_data(as_text=True)
    assert f'action="/bookings/{rid}/cancel"' in html
    assert 'name="back" value="/sessions"' in html
    assert "data-confirm=" in html
    out = test_client.post(f"/bookings/{rid}/cancel", data={"back": "/sessions"})
    assert out.headers["Location"].endswith("/sessions")
    assert test_client.get(f"/sessions/{rid}").status_code == 410
    assert _agent(test_client, 1).get_json()["sessions"] == []


def _changes(client):
    """Whether the reservations in the app can change a booking (an older
    one cannot, and the pages then offer nothing)."""
    return "reservations.change" in client.application.view_functions


def test_a_session_offers_more_or_less_time(test_client):
    ana = _user(test_client, "ana@us.es")
    rid = _booking(test_client, ana)
    login(test_client, "ana@us.es", "test1234")
    change = f'href="/bookings/{rid}/change?back=/sessions/{rid}"'
    page = test_client.get(f"/sessions/{rid}").get_data(as_text=True)
    listed = test_client.get("/sessions").get_data(as_text=True)
    if _changes(test_client):
        assert page.count(change) == 2  # next to «until» and with the actions
        assert f'href="/bookings/{rid}/change?back=/sessions"' in listed
    else:
        assert f"/bookings/{rid}/change" not in page + listed


def test_a_booking_not_on_yet_can_be_brought_forward(test_client):
    ana = _user(test_client, "ana@us.es")
    later = _booking(test_client, ana, starts=5)
    over = _booking(test_client, ana, starts=-4, hours=1)
    login(test_client, "ana@us.es", "test1234")
    early = test_client.get(f"/sessions/{later}").get_data(as_text=True)
    late = test_client.get(f"/sessions/{over}").get_data(as_text=True)
    if _changes(test_client):
        assert f"/bookings/{later}/change" in early
    assert f"/bookings/{over}/change" not in late


def test_other_features_share_folders_with_a_session(test_client):
    from splent_io.splent_feature_lab_sessions.services import (
        register_shared_folders,
        remove_shared_folders,
    )

    ana = _user(test_client, "ana@us.es")
    rid = _booking(test_client, ana)

    def team(r):
        if r.user.email != "ana@us.es":
            return []
        return [
            {"name": "team", "path": "/datos/team", "label": "Shared notes"},
            {"name": "team", "path": "/elsewhere", "label": "twice"},
        ]

    def broken(r):
        raise RuntimeError("boom")

    register_shared_folders(broken)
    register_shared_folders(team)
    try:
        (session,) = _agent(test_client, 1).get_json()["sessions"]
        assert session["shared"] == [{"name": "team", "path": "/datos/team"}]
        login(test_client, "ana@us.es", "test1234")
        html = test_client.get(f"/sessions/{rid}").get_data(as_text=True)
        assert "<code>~/groups/team</code> Shared notes" in html
    finally:
        remove_shared_folders(team)
        remove_shared_folders(broken)
    assert _agent(test_client, 1).get_json()["sessions"][0]["shared"] == []


def test_the_agents_say_which_models_they_have_downloaded(test_client):
    from splent_io.splent_feature_lab_sessions.services import cached_by_node
    from splent_io.splent_feature_reservations.registry import cached_where

    headers = {"Authorization": f"Bearer {TOKEN}"}

    def report(node, cached):
        return test_client.post(
            f"/sessions/api/node/{node}",
            json={"sessions": [], "cached": cached},
            headers=headers,
        )

    assert (
        report(1, ["Qwen/Qwen3-8B", "openai/gpt-oss-20b", "../etc", 7]).status_code
        == 200
    )
    assert report(2, ["Qwen/Qwen3-8B"]).status_code == 200
    with test_client.application.app_context():
        assert cached_by_node() == {
            "qwen/qwen3-8b": [1, 2],
            "openai/gpt-oss-20b": [1],
        }
    # What a machine says replaces what it said before.
    report(1, ["openai/gpt-oss-20b"])
    # A report without the list leaves it as it was.
    test_client.post("/sessions/api/node/2", json={"sessions": []}, headers=headers)
    with test_client.application.app_context():
        assert cached_where() == {"qwen/qwen3-8b": [2], "openai/gpt-oss-20b": [1]}
    # GGUF quantisations and branches keep their names; the spelling too.
    report(1, ["acme/Next-GGUF:UD-IQ4_XS", "acme/model@v2", "acme/x:", "a/b@c/d"])
    with test_client.application.app_context():
        from splent_io.splent_feature_reservations.registry import cached_spelling

        assert cached_by_node()["acme/next-gguf:ud-iq4_xs"] == [1]
        assert cached_by_node()["acme/model@v2"] == [1]
        assert "acme/x:" not in cached_by_node()
        assert (
            cached_spelling()["acme/next-gguf:ud-iq4_xs"] == "acme/Next-GGUF:UD-IQ4_XS"
        )


def test_a_code_session_lists_the_models_of_its_machine(test_client):
    from splent_io.splent_feature_lab_sessions.models import CachedModel

    headers = {"Authorization": f"Bearer {TOKEN}"}
    test_client.post(
        "/sessions/api/node/1",
        json={
            "sessions": [],
            "cached": ["acme/Small-3B", "acme/Next-GGUF:Q4", "acme/big"],
            "sizes": {"acme/Small-3B": 5.7, "acme/Next-GGUF:Q4": 87.2, "x/y": True},
        },
        headers=headers,
    )
    test_client.post(
        "/sessions/api/node/2",
        json={"sessions": [], "cached": ["other/node-two"]},
        headers=headers,
    )
    with test_client.application.app_context():
        gib = {r.name: r.gib for r in CachedModel.query.filter_by(node=1)}
        assert gib == {
            "acme/Small-3B": 5.7,
            "acme/Next-GGUF:Q4": 87.2,
            "acme/big": None,
        }
    # A later report without sizes keeps the ones known.
    test_client.post(
        "/sessions/api/node/1",
        json={"sessions": [], "cached": ["acme/Small-3B"]},
        headers=headers,
    )
    with test_client.application.app_context():
        assert CachedModel.query.filter_by(node=1).one().gib == 5.7
    test_client.post(
        "/sessions/api/node/1",
        json={
            "sessions": [],
            "cached": ["acme/Small-3B", "acme/Next-GGUF:Q4"],
            "sizes": {"acme/Next-GGUF:Q4": 87.2},
        },
        headers=headers,
    )

    ana = _user(test_client, "ana@us.es")
    rid = _booking(test_client, ana, mode="code")
    login(test_client, "ana@us.es", "test1234")
    html = test_client.get(f"/sessions/{rid}").get_data(as_text=True)
    assert "<code>acme/Small-3B</code>" in html and ">5.7<" in html
    assert ">87.2<" in html and ">GGUF<" in html
    assert "other/node-two" not in html  # another machine's
    logout(test_client)
    # A model session does not list them.
    bea = _user(test_client, "bea@us.es")
    mid = _booking(test_client, bea, nodes="1")
    login(test_client, "bea@us.es", "test1234")
    assert "acme/Small-3B" not in test_client.get(f"/sessions/{mid}").get_data(
        as_text=True
    )


def test_the_agents_say_how_long_each_model_took_to_start(test_client):
    from splent_io.splent_feature_reservations.registry import start_minutes

    headers = {"Authorization": f"Bearer {TOKEN}"}

    def report(node, times):
        return test_client.post(
            f"/sessions/api/node/{node}",
            json={"sessions": [], "cached": [], "start_times": times},
            headers=headers,
        )

    assert (
        report(
            1,
            {
                "Qwen/Qwen3-8B": 54,
                "google/gemma-4-31B-it": 185.4,
                "../etc": 10,
                "acme/x": "soon",
                "acme/y": True,
                "acme/z": -3,
            },
        ).status_code
        == 200
    )
    assert report(2, {"Qwen/Qwen3-8B": 74, "acme/Next-GGUF:Q4": 125}).status_code == 200
    with test_client.application.app_context():
        # The mean of the machines, by the name as booked.
        assert start_minutes() == {
            "qwen/qwen3-8b": 1,
            "google/gemma-4-31b-it": 3,
            "acme/next-gguf:q4": 2,
        }
    # What a machine says replaces what it said before; a report without
    # the times leaves them as they were.
    report(1, {"Qwen/Qwen3-8B": 300})
    test_client.post("/sessions/api/node/2", json={"sessions": []}, headers=headers)
    with test_client.application.app_context():
        assert start_minutes() == {"qwen/qwen3-8b": 3, "acme/next-gguf:q4": 2}


def test_first_starts_and_sizes_give_every_model_an_expected_start(test_client):
    from splent_io.splent_feature_lab_sessions import services
    from splent_io.splent_feature_reservations.registry import start_estimate

    headers = {"Authorization": f"Bearer {TOKEN}"}

    def report(node, **extra):
        return test_client.post(
            f"/sessions/api/node/{node}",
            json={"sessions": [], "cached": [], **extra},
            headers=headers,
        )

    # Three models from the disk (100 s + 10 s per GiB) and one first start
    # that downloaded 20 GiB in 700 s: 300 s of loading, 20 s per GiB.
    report(
        1,
        start_times={"acme/a": 150, "acme/b": 200, "acme/c": 300},
        first_starts={"acme/d": 700, "acme/bad": "x"},
        sizes={"acme/a": 5, "acme/b": 10, "acme/c": 20, "acme/d": 20, "acme/e": True},
    )
    with test_client.application.app_context():
        est = services.start_estimates(
            [
                ("acme/a", 20, True),  # measured from the disk
                ("acme/d", 40, False),  # measured downloading
                ("acme/a", 20, False),  # measured from the disk, not there now
                ("acme/new", 54, False),  # never seen: from the RAM it takes
                ("acme/new-gguf:Q4", 30, True),
                ("acme/tiny", 8, False),  # no size to go by
            ]
        )
        assert est["acme/a"] == (round(150 + 20 * 5), False)
        assert est["acme/d"] == (700, True)
        weights = (54 - 10) / 1.1 * 1e9 / 2**30
        assert est["acme/new"] == (round(100 + 10 * weights + 20 * weights), False)
        gguf = 20 * 1e9 / 2**30
        assert est["acme/new-gguf:q4"] == (round(100 + 10 * gguf), False)
        assert "acme/tiny" not in est
        assert services.start_estimates([("acme/a", 20, True)]) == {
            "acme/a": (150, True)
        }
        assert start_estimate("acme/d", 40, False) == {
            "minutes": 12,
            "measured": True,
            "download": True,
        }
    # An older agent (no first starts) leaves those it never sent.
    report(1, start_times={"acme/a": 160})
    with test_client.application.app_context():
        assert services.start_estimates([("acme/d", 40, False)]) == {
            "acme/d": (700, True)
        }


def test_with_nothing_measured_the_defaults_say_something(test_client):
    from splent_io.splent_feature_lab_sessions import services

    with test_client.application.app_context():
        gib = 50 * 1e9 / 2**30
        assert services.start_estimates([("acme/m", 65, False)]) == {
            "acme/m": (
                round(
                    services.LOAD_BASE
                    + (services.LOAD_PER_GIB + services.DOWNLOAD_PER_GIB) * gib
                ),
                False,
            )
        }


def test_the_agent_is_told_what_a_start_should_take(test_client):
    ana = _user(test_client, "ana@us.es")
    _booking(test_client, ana, gb=32)
    [session] = _agent(test_client, 1).get_json()["sessions"]
    weights = (32 - 10) / 1.1 * 1e9 / 2**30
    from splent_io.splent_feature_lab_sessions import services

    assert session["expected_start"] == round(
        services.LOAD_BASE
        + (services.LOAD_PER_GIB + services.DOWNLOAD_PER_GIB) * weights
    )
    _booking(test_client, ana, mode="code", nodes="2")
    [code] = _agent(test_client, 2).get_json()["sessions"]
    assert code["expected_start"] is None


def _kept(client, node, ids):
    return client.post(
        f"/sessions/api/node/{node}",
        json={"sessions": [], "saved": [{"id": i} for i in ids]},
        headers={"Authorization": f"Bearer {TOKEN}"},
    )


def test_a_kept_session_can_be_continued_with_its_files(test_client, spanish):
    from splent_io.splent_feature_lab_storage.models import StorageAccount

    ana = _user(test_client, "ana@us.es")
    with test_client.application.app_context():
        db.session.add(
            StorageAccount(user_id=ana, username="ana", uid=3001, status="ready")
        )
        db.session.commit()
    old = _booking(test_client, ana, starts=-3, hours=2)
    # Only the machine it ran on can say it kept it.
    assert _kept(test_client, 2, [old]).status_code == 200
    login(test_client, "ana@us.es", "test1234")
    html = test_client.get("/sessions").get_data(as_text=True)
    assert f"/sessions/{old}/continue" not in html
    assert _kept(test_client, 1, [old, "x", 99999]).status_code == 200
    html = test_client.get("/sessions").get_data(as_text=True)
    assert f'action="/sessions/{old}/continue"' in html
    assert f"storage/past-sessions/session-{old}" in html
    assert ">Continuar</button>" in html

    out = test_client.post(f"/sessions/{old}/continue")
    assert out.status_code == 302
    new = int(out.headers["Location"].rstrip("/").rsplit("/", 1)[1])
    assert new != old
    with test_client.application.app_context():
        r = db.session.get(Reservation, new)
        # The same model; its memory is what booking it asks for today.
        assert r.model == "Qwen/Qwen3-8B" and r.mode == "model"
        assert r.start <= _now() < r.end
        assert timedelta(hours=2) <= r.end - r.start <= timedelta(hours=2, minutes=30)
        node = r.node_list[0]
    [session] = _agent(test_client, node).get_json()["sessions"]
    assert session["id"] == new and session["restore"] == f"session-{old}"
    page = test_client.get(f"/sessions/{new}").get_data(as_text=True)
    assert f"continúa la sesión {old}" in page


def test_only_a_kept_session_of_yours_that_is_over_continues(test_client):
    ana = _user(test_client, "ana@us.es")
    _user(test_client, "bea@us.es")
    over = _booking(test_client, ana, starts=-3, hours=2)
    unkept = _booking(test_client, ana, starts=-6, hours=2)
    on = _booking(test_client, ana)
    _kept(test_client, 1, [over, on])
    login(test_client, "bea@us.es", "test1234")
    assert test_client.post(f"/sessions/{over}/continue").status_code == 404
    logout(test_client)
    login(test_client, "ana@us.es", "test1234")
    assert test_client.post(f"/sessions/{unkept}/continue").status_code == 404
    assert test_client.post(f"/sessions/{on}/continue").status_code == 409
    # Without a storage folder it still books; the agent has nothing to
    # bring back.
    out = test_client.post(f"/sessions/{over}/continue")
    assert out.status_code == 302


def test_a_continued_session_lasts_what_the_old_one_did(test_client):
    from splent_io.splent_feature_lab_sessions.services import continue_window
    from splent_io.splent_feature_reservations import timeutil

    class Old:
        start = datetime(2026, 11, 13, 9, 0)
        end = datetime(2026, 11, 13, 10, 10)  # ended early

    with test_client.application.app_context():
        now = timeutil.to_utc(datetime(2026, 11, 13, 17, 12, 40))
        start, end = continue_window(Old, now)
        assert timeutil.to_local(start) == datetime(2026, 11, 13, 17, 12)
        assert timeutil.to_local(end) == datetime(2026, 11, 13, 18, 22)
        # Twenty minutes: half an hour, the least a booking lasts.
        Old.end = datetime(2026, 11, 13, 9, 20)
        start, end = continue_window(Old, now)
        assert timeutil.to_local(end) == datetime(2026, 11, 13, 17, 42)


def test_the_chat_looks_like_a_chat(test_client, spanish):
    ana = _user(test_client, "ana@us.es")
    rid = _booking(test_client, ana)
    login(test_client, "ana@us.es", "test1234")
    html = test_client.get(
        f"/sessions/{rid}/chat", headers={"Accept-Language": "es"}
    ).get_data(as_text=True)
    with test_client.application.app_context():
        assert f'data-key="{api_key(rid)}"' in html
    for piece in ('id="lc-log"', 'role="log"', 'id="lc-input"', 'id="lc-send"'):
        assert piece in html
    assert 'aria-label="Ir al último mensaje"' in html
    assert "durante %(s)s s" in html and '"Detener"' in html
    assert "Nuevo chat" in html and "Volver a la sesión" in html


# -- what the chat can do besides talking ----------------------------------


def test_the_chat_searches_only_where_there_is_a_search(
    test_client, spanish, monkeypatch
):
    from splent_io.splent_feature_lab_sessions import chat_tools

    ana = _user(test_client, "ana@us.es")
    rid = _booking(test_client, ana)
    login(test_client, "ana@us.es", "test1234")
    monkeypatch.setitem(test_client.application.config, "LAB_SESSIONS_SEARCH_URL", "")
    assert 'id="lc-web"' not in test_client.get(f"/sessions/{rid}/chat").get_data(
        as_text=True
    )
    url = f"/sessions/{rid}/chat/search"
    assert test_client.post(url, json={"q": "x"}).status_code == 404

    monkeypatch.setitem(
        test_client.application.config, "LAB_SESSIONS_SEARCH_URL", "http://searxng:8080"
    )
    html = test_client.get(
        f"/sessions/{rid}/chat", headers={"Accept-Language": "es"}
    ).get_data(as_text=True)
    assert 'id="lc-web"' in html and "Buscar en internet" in html
    assert f'data-search="{url}"' in html
    asked = []
    monkeypatch.setattr(
        chat_tools,
        "search",
        lambda base, q, lang: asked.append((base, q, lang)) or [{"url": "https://a/"}],
    )
    res = test_client.post(url, json={"q": "  qué   es  un Spark ", "lang": "es"})
    assert res.get_json() == {
        "query": "qué es un Spark",
        "results": [{"url": "https://a/"}],
    }
    assert asked == [("http://searxng:8080", "qué es un Spark", "es")]
    assert res.headers["Cache-Control"].startswith("no-store")
    assert test_client.post(url, json={"q": "   "}).status_code == 400


def test_the_chat_reads_documents_and_says_why_not(test_client, spanish, monkeypatch):
    import io

    ana = _user(test_client, "ana@us.es")
    rid = _booking(test_client, ana)
    login(test_client, "ana@us.es", "test1234")
    url = f"/sessions/{rid}/chat/file"
    assert test_client.post(url, data={}).status_code == 400
    res = test_client.post(
        url,
        data={"file": (io.BytesIO(b"MZ"), "tool.exe")},
        content_type="multipart/form-data",
        headers={"Accept-Language": "es"},
    )
    assert res.status_code == 422
    assert res.get_json() == {"error": "ese tipo de archivo no se puede leer"}
    res = test_client.post(
        f"/sessions/{rid}/chat/read",
        json={"url": "http://10.200.0.11:8000/v1/models"},
    )
    assert res.status_code == 422 and res.get_json()["error"]


def test_the_chat_tools_are_the_owners_while_the_booking_is_on(test_client):
    ana = _user(test_client, "ana@us.es")
    _user(test_client, "bea@us.es")
    rid = _booking(test_client, ana)
    old = _booking(test_client, ana, starts=-6, hours=1)
    code = _booking(test_client, ana, mode="code", nodes="2")
    paths = ("chat/read", "chat/file", "chat/search")
    for path in paths:
        assert test_client.post(f"/sessions/{rid}/{path}").status_code in (302, 401)
    login(test_client, "bea@us.es", "test1234")
    for path in paths:
        assert test_client.post(f"/sessions/{rid}/{path}").status_code == 404
    logout(test_client)
    login(test_client, "ana@us.es", "test1234")
    for path in paths:
        assert test_client.post(f"/sessions/{old}/{path}").status_code == 410
        assert test_client.post(f"/sessions/{code}/{path}").status_code == 404


# -- incidents ----------------------------------------------------------------


def _problems(client, node, problems, token=TOKEN):
    return client.post(
        f"/sessions/api/node/{node}",
        json={"sessions": [], "problems": problems},
        headers={"Authorization": f"Bearer {token}"},
    )


def _admin(client, email="boss@us.es"):
    with client.application.app_context():
        user = User(email=email, active=True, role="admin")
        user.set_password("test1234")
        db.session.add(user)
        db.session.commit()
    login(client, email, "test1234")


def test_what_goes_wrong_on_a_machine_is_kept_for_the_admin(test_client):
    ana = _user(test_client, "ana@us.es")
    rid = _booking(test_client, ana)
    log = "loading...\nValueError: max_num_seqs (256) exceeds available Mamba cache blocks (233)"
    assert (
        _problems(
            test_client,
            1,
            [
                {
                    "kind": "model",
                    "id": rid,
                    "summary": "ValueError: max_num_seqs (256) exceeds available Mamba cache blocks (233)",
                    "detail": log,
                },
                {
                    "kind": "reshard",
                    "model": "google/gemma-4-31B-it",
                    "summary": "no room",
                },
            ],
        ).status_code
        == 200
    )
    _admin(test_client)
    html = test_client.get("/sessions/admin/incidents").get_data(as_text=True)
    assert "ana@us.es" in html and f"#{rid}" in html
    assert "Qwen/Qwen3-8B" in html  # taken from the booking
    assert "google/gemma-4-31B-it" in html
    assert "Mamba cache blocks" in html and "loading..." in html
    assert "Spark 1" in html
    assert 'href="/sessions/admin/incidents"' in html  # in the admin menu


def test_the_incidents_page_is_for_administrators(test_client):
    _user(test_client, "ana@us.es")
    login(test_client, "ana@us.es", "test1234")
    assert test_client.get("/sessions/admin/incidents").status_code in (302, 403)
    assert test_client.post("/sessions/admin/incidents/reviewed").status_code in (
        302,
        403,
    )
    html = test_client.get("/my-bookings").get_data(as_text=True)
    assert 'href="/sessions/admin/incidents"' not in html


def test_incidents_need_the_token_and_a_known_kind(test_client):
    from splent_io.splent_feature_lab_sessions.models import LabIncident

    assert (
        _problems(test_client, 1, [{"kind": "model"}], token="nope").status_code == 401
    )
    _problems(
        test_client,
        2,
        [
            {"kind": "whatever", "summary": "x"},
            "not a dict",
            {
                "kind": "start",
                "summary": "a\x00b" + "y" * 400,
                "detail": "z" * 20000,
                "id": "x",
            },
        ]
        + [{"kind": "agent", "summary": str(n)} for n in range(40)],
    )
    with test_client.application.app_context():
        rows = LabIncident.query.all()
        assert len(rows) == 18  # at most 20 per report, the bad ones dropped
        start = next(r for r in rows if r.kind == "start")
        assert start.node == 2 and start.reservation_id is None
        assert start.summary.startswith("aby") and len(start.summary) == 300
        assert len(start.detail) == 8000


def test_a_report_with_incidents_is_announced_once(test_client):
    from splent_io.splent_feature_lab_sessions.signals import lab_incident

    heard = []

    def listen(sender, incidents, **kwargs):
        heard.append([(i.kind, i.node, i.summary) for i in incidents])

    app = test_client.application
    lab_incident.connect(listen, app)
    try:
        _problems(test_client, 1, [{"kind": "whatever", "summary": "x"}])
        _problems(
            test_client,
            1,
            [
                {"kind": "mining", "summary": "xmrig"},
                {"kind": "gpu", "summary": "100 %"},
            ],
        )
    finally:
        lab_incident.disconnect(listen, app)
    assert heard == [[("mining", 1, "xmrig"), ("gpu", 1, "100 %")]]


def test_marking_incidents_as_reviewed_clears_the_badge(test_client):
    from splent_io.splent_feature_lab_sessions.services import unreviewed_incidents

    _problems(test_client, 1, [{"kind": "save", "summary": "rsync failed"}] * 3)
    _admin(test_client)
    with test_client.application.app_context():
        assert unreviewed_incidents() == 3
    html = test_client.get("/sessions/admin/incidents").get_data(as_text=True)
    assert "/sessions/admin/incidents/reviewed" in html
    test_client.post("/sessions/admin/incidents/reviewed")
    with test_client.application.app_context():
        assert unreviewed_incidents() == 0
    html = test_client.get("/sessions/admin/incidents").get_data(as_text=True)
    assert "rsync failed" in html  # still there, just seen
    assert "/sessions/admin/incidents/reviewed" not in html


def test_old_incidents_go_away(test_client):
    from splent_io.splent_feature_lab_sessions.models import LabIncident

    with test_client.application.app_context():
        db.session.add(
            LabIncident(
                node=1, kind="agent", summary="old", at=_now() - timedelta(days=91)
            )
        )
        db.session.commit()
    _problems(test_client, 1, [{"kind": "agent", "summary": "new"}])
    with test_client.application.app_context():
        assert [r.summary for r in LabIncident.query.all()] == ["new"]


# -- telling the owner ------------------------------------------------------


def _listening(app):
    """What session-ready and session-ending said, as they say it."""
    from splent_io.splent_feature_lab_sessions import services, signals

    services._USED.clear()
    heard = []

    def ready(sender, reservation, **kwargs):
        heard.append(("ready", reservation.id))

    def ending(sender, reservation, minutes, options, **kwargs):
        heard.append(("ending", reservation.id, minutes, [s for s, _ in options]))

    signals.session_ready.connect(ready, app)
    signals.session_ending.connect(ending, app)
    return heard, lambda: (
        signals.session_ready.disconnect(ready, app),
        signals.session_ending.disconnect(ending, app),
    )


def test_the_owner_is_told_once_when_the_session_is_ready(test_client):
    owner = _user(test_client, "ready@us.es")
    rid = _booking(test_client, owner)
    heard, stop = _listening(test_client.application)
    try:
        _ready(test_client, rid, model="starting", console="ready")
        assert heard == []  # the console alone is not a model booking ready
        _ready(test_client, rid)
        _ready(test_client, rid)
    finally:
        stop()
    assert heard == [("ready", rid)]


def test_a_code_booking_is_ready_with_its_console(test_client):
    owner = _user(test_client, "code@us.es")
    rid = _booking(test_client, owner, mode="code")
    heard, stop = _listening(test_client.application)
    try:
        _agent(test_client, 1, [{"id": rid, "console": "ready"}])
    finally:
        stop()
    assert heard == [("ready", rid)]


def test_the_owner_is_told_before_the_end_once_per_end(test_client):
    owner = _user(test_client, "ending@us.es")
    rid = _booking(test_client, owner, starts=-2, hours=2.2)  # 12 minutes left
    heard, stop = _listening(test_client.application)
    try:
        _ready(test_client, rid)
        _ready(test_client, rid)
        with test_client.application.app_context():
            r = db.session.get(Reservation, rid)
            r.end += timedelta(minutes=30)  # extended: 42 minutes left
            db.session.commit()
        _ready(test_client, rid)
        with test_client.application.app_context():
            r = db.session.get(Reservation, rid)
            r.end -= timedelta(minutes=29)  # 13 minutes left, a new end
            db.session.commit()
        _ready(test_client, rid)
    finally:
        stop()
    endings = [h for h in heard if h[0] == "ending"]
    assert [h[:3] for h in endings] == [("ending", rid, 12), ("ending", rid, 13)]
    assert endings[0][3] == [30, 60, 120]  # nothing after it


def test_the_ending_mail_offers_only_what_is_free(test_client):
    owner = _user(test_client, "full@us.es")
    other = _user(test_client, "next@us.es")
    rid = _booking(test_client, owner, starts=-2, hours=2.2, gb=80)
    _booking(test_client, other, starts=0.2 + 45 / 60, hours=2, gb=80)
    heard, stop = _listening(test_client.application)
    try:
        _ready(test_client, rid)
    finally:
        stop()
    assert [h for h in heard if h[0] == "ending"] == [("ending", rid, 12, [30])]


def test_short_bookings_are_not_told_they_end(test_client):
    owner = _user(test_client, "short@us.es")
    rid = _booking(test_client, owner, starts=-0.25, hours=0.45)  # 30 minutes
    heard, stop = _listening(test_client.application)
    try:
        _ready(test_client, rid)
    finally:
        stop()
    assert heard == [("ready", rid)]


def test_going_in_is_noted_once(test_client):
    from splent_io.splent_feature_lab_sessions.models import LabSession

    owner = _user(test_client, "used@us.es")
    rid = _booking(test_client, owner)
    heard, stop = _listening(test_client.application)
    stop()
    _ready(test_client, rid)
    with test_client.application.app_context():
        assert db.session.get(LabSession, rid).used_at is None
    assert _gate(test_client, "/v1/models", f"Bearer {api_key(rid)}").status_code == 200
    with test_client.application.app_context():
        first = db.session.get(LabSession, rid).used_at
    assert first is not None
    _gate(test_client, "/v1/models", f"Bearer {api_key(rid)}")
    with test_client.application.app_context():
        assert db.session.get(LabSession, rid).used_at == first


# -- usage --------------------------------------------------------------------


def test_usage_counts_people_models_busy_and_unused(test_client):
    from splent_io.splent_feature_lab_sessions.models import LabSession
    from splent_io.splent_feature_lab_sessions.usage import usage

    ada = _user(test_client, "usage-ada@us.es")
    bob = _user(test_client, "usage-bob@us.es")
    a = _booking(test_client, ada, starts=-5, hours=2)
    b = _booking(test_client, bob, starts=-2, hours=1, mode="code")
    old = _booking(test_client, bob, starts=-40 * 24, hours=1)
    on = _booking(test_client, bob, starts=-0.5, hours=2, nodes="2")
    with test_client.application.app_context():
        db.session.add(LabSession(reservation_id=a, node=1, used_at=_now()))
        db.session.commit()
        u = usage(7, now=_now())
        people = {p["who"]: p for p in u["people"]}
        assert people["usage-ada@us.es"]["hours"] == pytest.approx(2)
        assert people["usage-ada@us.es"]["unused"] == 0
        assert people["usage-bob@us.es"]["sessions"] == 2
        assert people["usage-bob@us.es"]["hours"] == pytest.approx(1.5)
        # Over and nobody went in; the one still on is not counted yet.
        assert people["usage-bob@us.es"]["unused"] == 1
        assert [x["booking"].id for x in u["unused"]] == [b]
        assert old not in [x["booking"].id for x in u["unused"]]
        assert on not in [x["booking"].id for x in u["unused"]]
        assert u["people"][0]["who"] == "usage-ada@us.es"
        models = {m["what"]: m for m in u["models"]}
        assert models["Qwen/Qwen3-8B"]["people"] == 2
        assert models["JupyterLab"]["sessions"] == 1
        assert sum(w["busy"][0] for w in u["weeks"]) > 0
        assert sum(w["busy"][1] for w in u["weeks"]) > 0


def test_overlapping_bookings_are_busy_once():
    from splent_io.splent_feature_lab_sessions.usage import _covered

    t = datetime(2026, 11, 2)

    def h(n):
        return t + timedelta(hours=n)

    assert _covered([(h(1), h(3)), (h(2), h(4)), (h(6), h(7))], h(0), h(10)) == 4 * 3600
    assert _covered([(h(-2), h(1))], h(0), h(10)) == 3600


def test_the_usage_page_is_for_administrators(test_client):
    who = _user(test_client, "usage-ana@us.es")
    _booking(test_client, who, starts=-3, hours=1)
    login(test_client, "usage-ana@us.es", "test1234")
    assert test_client.get("/sessions/admin/usage").status_code in (302, 403)
    logout(test_client)
    _admin(test_client, "usage-boss@us.es")
    for days in ("7", "30", "90", "x"):
        page = test_client.get("/sessions/admin/usage?days=" + days)
        assert page.status_code == 200
    html = page.get_data(as_text=True)
    assert "usage-ana@us.es" in html and "Qwen/Qwen3-8B" in html
    assert 'href="/sessions/admin/usage"' in html
    logout(test_client)


# -- what a notebook uses, and the images of each machine --------------------


def _uses(client, rid, used, gpu=0, limit=40960, node=1):
    return _agent(
        client,
        node,
        [
            {
                "id": rid,
                "model": None,
                "console": "ready",
                "memory_used_mb": used,
                "gpu_memory_mb": gpu,
                "memory_limit_mb": limit,
            }
        ],
    )


def test_a_notebook_shows_what_it_uses(test_client, spanish):
    ana = _user(test_client, "ana@us.es")
    rid = _booking(test_client, ana, mode="code", gb=40)
    login(test_client, "ana@us.es", "test1234")
    page = test_client.get(f"/sessions/{rid}").get_data(as_text=True)
    assert "data-ls-used hidden" in page
    assert "Cambiar tiempo o memoria" in page

    _uses(test_client, rid, 10240, gpu=2048)
    assert test_client.get(f"/sessions/{rid}/state").get_json()["used_gb"] == 12.0
    page = test_client.get(f"/sessions/{rid}").get_data(as_text=True)
    assert "Usa 12 GB de 40 GB" in page and "data-ls-used hidden" not in page

    # In the reader's language, and the page's script fills in the same text.
    _uses(test_client, rid, 10035)
    page = test_client.get(f"/sessions/{rid}").get_data(as_text=True)
    assert "Usa 9,8 GB de 40 GB" in page and "Usa {used} GB de 40 GB" in page


def test_what_a_notebook_uses_is_checked(test_client):
    from splent_io.splent_feature_lab_sessions.models import LabSession

    ana = _user(test_client, "ana@us.es")
    rid = _booking(test_client, ana, mode="code")
    _uses(test_client, rid, -5, gpu="x", limit=10**12)
    with test_client.application.app_context():
        row = db.session.get(LabSession, rid)
        assert (row.memory_used_mb, row.gpu_memory_mb, row.memory_limit_mb) == (
            0,
            None,
            10**7,
        )
    # A report without it forgets it: the lab is not running.
    _ready(test_client, rid, model=None)
    with test_client.application.app_context():
        assert db.session.get(LabSession, rid).memory_used_mb is None


def test_a_model_shows_no_use(test_client):
    ana = _user(test_client, "ana@us.es")
    rid = _booking(test_client, ana)
    login(test_client, "ana@us.es", "test1234")
    _uses(test_client, rid, 10240)
    assert test_client.get(f"/sessions/{rid}/state").get_json()["used_gb"] is None
    page = test_client.get(f"/sessions/{rid}").get_data(as_text=True)
    assert "<small data-ls-used" not in page


def test_a_notebook_gets_less_memory_only_down_to_what_it_uses(test_client):
    from splent_io.splent_feature_lab_sessions.models import LabSession
    from splent_io.splent_feature_lab_sessions.services import memory_floor

    ana = _user(test_client, "ana@us.es")
    rid = _booking(test_client, ana, mode="code", gb=40)
    with test_client.application.app_context():
        r = db.session.get(Reservation, rid)
        assert memory_floor(r) == (None, None)  # nothing said yet
    _uses(test_client, rid, 10240, gpu=2048)
    with test_client.application.app_context():
        r = db.session.get(Reservation, rid)
        assert memory_floor(r) == (16, None)  # 12 GB, a tenth more and 2
        row = db.session.get(LabSession, rid)
        row.updated_at -= timedelta(minutes=2)
        db.session.commit()
        assert memory_floor(r) == (None, None)  # said too long ago


def test_reservations_asks_the_floor_before_a_notebook_gets_less(test_client):
    from splent_io.splent_feature_reservations import registry

    if not hasattr(registry, "register_memory_floor"):
        pytest.skip("this reservations cannot change a notebook's memory")
    ana = _user(test_client, "ana@us.es")
    rid = _booking(test_client, ana, mode="code", gb=40)
    _uses(test_client, rid, 10240, gpu=2048)
    with test_client.application.app_context():
        assert registry.memory_floor(db.session.get(Reservation, rid)) == (16, None)


def _images(client, node, images):
    return client.post(
        f"/sessions/api/node/{node}",
        json={"sessions": [], "images": images},
        headers={"Authorization": f"Bearer {TOKEN}"},
    )


def test_the_agents_say_which_images_they_run(test_client):
    from splent_io.splent_feature_lab_sessions.services import images_of

    def kinds(node):
        with test_client.application.app_context():
            return {i.kind: i.image for i in images_of(node)}

    sent = {
        "lab": "nvcr.io/nvidia/pytorch:25.09-py3",
        "vllm": "vllm/vllm-openai:v0.11.0\x07",
        "llama": "",
        "Bad Kind": "x",
    }
    assert _images(test_client, 1, sent).status_code == 200
    assert kinds(1) == {
        "lab": "nvcr.io/nvidia/pytorch:25.09-py3",
        "vllm": "vllm/vllm-openai:v0.11.0",
    }
    assert kinds(2) == {}
    # What a machine says replaces what it said; without the list, it stays.
    _images(test_client, 1, {"lab": "nvcr.io/nvidia/pytorch:25.10-py3"})
    _agent(test_client, 1, [])
    assert kinds(1) == {"lab": "nvcr.io/nvidia/pytorch:25.10-py3"}
    _images(test_client, 1, ["not", "a", "dict"])
    assert kinds(1) == {"lab": "nvcr.io/nvidia/pytorch:25.10-py3"}


def test_the_technical_sheet_shows_the_images(test_client, spanish):
    from flask import render_template_string
    from flask_login import login_user
    from splent_framework.hooks.template_hooks import get_template_hooks

    from splent_io.splent_feature_lab_sessions.hooks import machine_images

    assert machine_images in get_template_hooks("node_monitor.machine.specs")
    _images(
        test_client,
        1,
        {"lab": "nvcr.io/nvidia/pytorch:25.09-py3", "vllm_next": "vllm/vllm:nightly"},
    )
    ana = _user(test_client, "ana@us.es")
    page = (
        "{% for h in get_template_hooks('node_monitor.machine.specs') %}"
        "{{ h(n) }}{% endfor %}"
    )
    with test_client.application.test_request_context():
        assert render_template_string(page, n=1).strip() == ""  # signed out
        login_user(db.session.get(User, ana))
        html = render_template_string(page, n=1)
        assert "<dt>JupyterLab</dt>" in html
        assert "<code>nvcr.io/nvidia/pytorch:25.09-py3</code>" in html
        assert "vLLM para modelos recientes" in html
        assert render_template_string(page, n=2).strip() == ""


# -- helpers of other features in the lab -------------------------------------


@pytest.fixture
def helpers(monkeypatch):
    """Only the helpers a test registers (the product may bring its own)."""
    from splent_io.splent_feature_lab_sessions import services

    monkeypatch.setattr(services, "_lab_helpers", {})
    return services


def test_a_helper_runs_where_its_feature_wants_it(test_client, helpers):
    ana = _user(test_client, "ana@us.es")
    bea = _user(test_client, "bea@us.es")
    one = _booking(test_client, ana, mode="code")
    two = _booking(test_client, bea, mode="code")
    heard, seen = [], []

    def wanted(r):
        return 1700000000 if r.id == one else None

    def record(reservation_id, said):
        heard.append((reservation_id, said))

    def state(r):
        seen.append(r.id)
        return {"state": "ready"}

    helpers.register_lab_helper("notes", wanted, record, state)
    sessions = {s["id"]: s for s in _agent(test_client, 1).get_json()["sessions"]}
    assert sessions[one]["helpers"] == {"notes": 1700000000}
    assert sessions[two]["helpers"] == {}

    said = {"state": "ready", "detail": "", "for": 1700000000}
    _agent(
        test_client,
        1,
        [
            {"id": one, "console": "ready", "helpers": {"notes": said, "other": said}},
            {"id": two, "console": "ready", "helpers": "not a dict"},
        ],
    )
    assert heard == [(one, said)]

    login(test_client, "ana@us.es", "test1234")
    state_json = test_client.get(f"/sessions/{one}/state").get_json()
    assert state_json["helpers"] == {"notes": {"state": "ready"}}
    assert seen == [one]


def test_a_helper_that_fails_is_left_out(test_client, helpers):
    ana = _user(test_client, "ana@us.es")
    rid = _booking(test_client, ana, mode="code")

    def broken(*args):
        raise RuntimeError("no")

    helpers.register_lab_helper("broken", broken, broken, broken)
    helpers.register_lab_helper("fine", lambda r: 5, lambda *a: None)
    [session] = _agent(test_client, 1).get_json()["sessions"]
    assert session["helpers"] == {"fine": 5}
    said = {"state": "ready", "detail": "", "for": 5}
    out = _agent(
        test_client, 1, [{"id": rid, "console": "ready", "helpers": {"broken": said}}]
    )
    assert out.status_code == 200
    login(test_client, "ana@us.es", "test1234")
    state_json = test_client.get(f"/sessions/{rid}/state").get_json()
    assert state_json["helpers"] == {} and state_json["console"] == "ready"


def test_a_helper_needs_a_name_the_agent_can_load(helpers):
    with pytest.raises(ValueError):
        helpers.register_lab_helper("../x", lambda r: None, lambda *a: None)
    with pytest.raises(ValueError):
        helpers.register_lab_helper("Notes", lambda r: None, lambda *a: None)


# -- runtimes, installs and the models every machine keeps --------------------

LLAMA_OLD = {
    "name": "llama",
    "label": "llama.cpp",
    "family": "llama",
    "serves": "gguf",
    "image": "ghcr.io/ggml-org/llama.cpp:server-cuda@sha256:aa",
    "version": "b12375",
    "capabilities": {
        "version": "b12375",
        "architectures": ["qwen3", "qwen4"],
        "pre_tokenizers": ["qwen2"],
    },
}
VLLM = {
    "name": "vllm",
    "label": "vLLM",
    "family": "vllm",
    "serves": "safetensors",
    "image": "nvcr.io/nvidia/vllm:26.09-py3@sha256:bb",
    "version": "0.29",
    "capabilities": {
        "version": "0.29",
        "architectures": ["Qwen3ForCausalLM"],
        "model_types": ["qwen3"],
    },
}
QWEN4_GGUF = {
    "name": "ggml-org/Qwen4-35B-A3B-GGUF:Q8_0",
    "format": "gguf",
    "gguf_arch": "qwen4",
    "pre_tokenizer": "qwen4",
    "files": {},
    "bytes": 1,
}


def _say(client, node, **payload):
    return client.post(
        f"/sessions/api/node/{node}",
        json={"sessions": [], **payload},
        headers={"Authorization": f"Bearer {TOKEN}"},
    )


def test_the_agents_say_their_runtimes_and_what_each_serves(test_client):
    from splent_io.splent_feature_lab_sessions.services import runtimes_of

    weird = {"name": "Bad Name", "family": "x", "serves": "y", "image": "z"}
    assert _say(test_client, 1, runtimes=[VLLM, LLAMA_OLD, weird]).status_code == 200
    with test_client.application.app_context():
        got = runtimes_of(1)
        assert [r["name"] for r in got] == ["vllm", "llama"]
        assert got[1]["capabilities"]["pre_tokenizers"] == ["qwen2"]
        assert runtimes_of(2) == []
    # Said again without capabilities (they did not change): they stay.
    plain = {k: v for k, v in LLAMA_OLD.items() if k != "capabilities"}
    _say(test_client, 1, runtimes=[plain])
    with test_client.application.app_context():
        got = runtimes_of(1)
        assert [r["name"] for r in got] == ["llama"]
        assert got[0]["capabilities"]["version"] == "b12375"


def test_a_model_is_bookable_only_where_a_runtime_serves_it(test_client, monkeypatch):
    from splent_io.splent_feature_lab_sessions import services

    services._facts_said.clear()
    monkeypatch.setattr(
        services._modelspec(), "facts_on_hub", lambda name, token, timeout: QWEN4_GGUF
    )
    with test_client.application.app_context():
        # No machine has said its runtimes: any machine.
        assert services.servable_nodes(QWEN4_GGUF["name"]) == (None, "")
    newer = dict(
        LLAMA_OLD,
        capabilities=dict(LLAMA_OLD["capabilities"], pre_tokenizers=["qwen2", "qwen4"]),
    )
    _say(test_client, 1, runtimes=[VLLM, LLAMA_OLD])
    _say(test_client, 2, runtimes=[VLLM, newer])
    with test_client.application.app_context():
        assert services.servable_nodes(QWEN4_GGUF["name"]) == (
            {2},
            "llama.cpp b12375 does not know the pre-tokenizer 'qwen4'",
        )
    _say(test_client, 2, runtimes=[VLLM, LLAMA_OLD])
    with test_client.application.app_context():
        able, why = services.servable_nodes(QWEN4_GGUF["name"])
        assert able == set() and "pre-tokenizer 'qwen4'" in why


def test_what_the_hub_cannot_say_refuses_nothing(test_client, monkeypatch):
    from splent_io.splent_feature_lab_sessions import services

    services._facts_said.clear()
    _say(test_client, 1, runtimes=[VLLM, LLAMA_OLD])
    spec = services._modelspec()

    def down(name, token, timeout):
        raise OSError("the Hub is down")

    monkeypatch.setattr(spec, "facts_on_hub", down)
    with test_client.application.app_context():
        assert services.servable_nodes("acme/m") == (None, "")

    def nothing(name, token, timeout):
        raise LookupError("acme/x-GGUF has no complete GGUF files for Q9")

    services._facts_said.clear()
    monkeypatch.setattr(spec, "facts_on_hub", nothing)
    with test_client.application.app_context():
        assert services.servable_nodes("acme/x-GGUF:Q9") == (
            set(),
            "acme/x-GGUF has no complete GGUF files for Q9",
        )


def test_every_machine_is_told_the_models_to_keep(test_client):
    ana = _user(test_client, "ana@us.es")
    _booking(test_client, ana, nodes="2", starts=5)
    _booking(test_client, ana, mode="code", starts=2)
    _say(test_client, 1, cached=["acme/Small-3B", "Qwen/Qwen3-8B"])
    _say(test_client, 2, cached=["acme/Next-GGUF:Q4"])
    for node in (1, 2):
        models = _agent(test_client, node).get_json()["models"]
        # The booked one first (once), then every one any machine has.
        assert models == ["Qwen/Qwen3-8B", "acme/Next-GGUF:Q4", "acme/Small-3B"]


def test_the_agents_say_what_they_install(test_client):
    from splent_io.splent_feature_lab_sessions.services import installs_of

    _say(
        test_client,
        1,
        installing={
            "Qwen/Qwen3-8B": {
                "state": "copying",
                "done": 5,
                "total": 10,
                "source": "machine 10.100.80.1",
            },
            "acme/odd": {"state": "unsupported", "error": "no runtime"},
            "acme/weird": {"state": "dancing"},
            "../bad": {"state": "failed"},
        },
    )
    with test_client.application.app_context():
        rows = {r.name: (r.state, r.done, r.total, r.error) for r in installs_of(1)}
    assert rows == {
        "Qwen/Qwen3-8B": ("copying", 5, 10, ""),
        "acme/odd": ("unsupported", 0, 0, "no runtime"),
    }
    _say(test_client, 1, installing={})
    with test_client.application.app_context():
        assert installs_of(1) == []


def test_the_keys_of_an_account_that_is_switched_off_stop_working(test_client):
    """A key needs no session, so signing the account out does not stop it."""
    ana = _user(test_client, "ana@us.es")
    rid = _booking(test_client, ana)
    _ready(test_client, rid)
    with test_client.application.app_context():
        asked = [
            (f"/console/{rid}/api", f"token {lab_key(rid)}"),
            ("/v1/models", f"Bearer {api_key(rid)}"),
        ]
    assert [_gate(test_client, *a).status_code for a in asked] == [200, 200]

    with test_client.application.app_context():
        db.session.get(User, ana).disable()
        db.session.commit()

    assert [_gate(test_client, *a).status_code for a in asked] == [403, 403]
