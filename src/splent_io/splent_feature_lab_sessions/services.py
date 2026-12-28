"""Sessions: what runs on a machine while a booking is on.

The booking is the source of truth. While a confirmed booking is on, its
first machine runs a JupyterLab for its owner and, for a model booking, a
vLLM server with the model. The machine's agent asks ``wanted(node)`` every
few seconds, starts what is missing, removes what is no longer wanted and
reports back with ``record``; when the booking ends (or its owner ends it)
it drops out of ``wanted`` and the agent removes it.

Nobody reaches a machine directly. The portal's gateway asks ``gate`` for
every request to ``/console/<id>/`` (the owner's session cookie) and
``/v1/`` (the booking's API key as a bearer) and forwards it only while the
booking is on. The keys are derived from SECRET_KEY and the booking, so
there is nothing to store and nothing to leak from the database.
"""

import hashlib
import hmac
import json
import math
import re
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import NamedTuple
from urllib.parse import parse_qs, urlsplit

from flask import current_app
from splent_framework.db import db
from splent_framework.services.BaseService import BaseService

from splent_io.splent_feature_lab_sessions.models import (
    FAILED,
    READY,
    STARTING,
    STATES,
    INCIDENT_KINDS,
    CachedModel,
    LabIncident,
    LabSession,
    ModelInstall,
    NodeImage,
    NodeRuntime,
    SavedSession,
    SessionResume,
    StartTime,
)
from splent_io.splent_feature_lab_sessions.repositories import LabSessionRepository

#: The port of a booking's model server and console on its machine: fixed by
#: the booking, so the agent and the gateway agree without telling each other.
MODEL_PORT_BASE = 30000
CONSOLE_PORT_BASE = 45000
PORT_SPAN = 15000

API_KEY = re.compile(r"^sk-spark-(\d{1,10})-([0-9a-f]{40})$")
LAB_KEY = re.compile(r"^spark-lab-(\d{1,10})-([0-9a-f]{40})$")
CONSOLE_PATH = re.compile(r"^/console/(\d{1,10})(?:/|$)")


#: A model as the machines name it: org/model, org/model@branch or
#: org/repo-GGUF:QUANT.
HF_NAME = re.compile(
    r"^[A-Za-z0-9][\w.-]{0,95}/[\w.-]{1,95}(?::[\w.-]{1,60}|@[\w.-]{1,100})?$"
)


def _gib_by_name(sizes) -> dict[str, float]:
    """The valid entries of an agent's ``{model: GiB}``."""
    gib = {}
    if isinstance(sizes, dict):
        for name, value in list(sizes.items())[:1000]:
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                if 0 < value < 2000:
                    gib[name] = float(value)
    return gib


def record_cache(node: int, names, sizes=None) -> None:
    """Keep what the agent of ``node`` lists as downloaded, replacing what it
    said before, with the GiB of each when it says (``sizes``). Anything that
    does not look like a Hugging Face id is dropped."""
    if not isinstance(names, list):
        return
    keep = {str(n) for n in names[:500] if isinstance(n, str) and HF_NAME.match(n)}
    gib = _gib_by_name(sizes)
    had = {row.name: row for row in CachedModel.query.filter_by(node=node)}
    for name, row in had.items():
        if name not in keep:
            db.session.delete(row)
    now = utcnow()
    for name in keep:
        row = had.get(name)
        if row is None:
            row = CachedModel(node=node, name=name)
            db.session.add(row)
        row.seen_at = now
        row.gib = gib.get(name, row.gib)
    db.session.commit()


def models_on(node: int) -> list[CachedModel]:
    """The models downloaded on ``node``, by name: what a code session can
    load from models-readonly."""
    try:
        rows = CachedModel.query.filter_by(node=node).all()
    except Exception:  # the column is not there yet (before the migration)
        db.session.rollback()
        return []
    return sorted(rows, key=lambda row: row.name.lower())


def cached_by_node(lower: bool = True) -> dict[str, list[int]]:
    """Each downloaded model (lowercase id, unless ``lower`` is off) and the
    machines that have it."""
    out = {}
    try:
        rows = CachedModel.query.order_by(CachedModel.node).all()
    except Exception:  # the table is not there yet (before the migration)
        db.session.rollback()
        return {}
    for row in rows:
        out.setdefault(row.name.lower() if lower else row.name, []).append(row.node)
    return out


def _seconds_by_name(times) -> dict[str, int]:
    """The valid entries of an agent's ``{model: seconds}``."""
    keep = {}
    if not isinstance(times, dict):
        return keep
    for name, seconds in list(times.items())[:500]:
        if not (isinstance(name, str) and HF_NAME.match(name)):
            continue
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)):
            continue
        if 0 < seconds < 12 * 3600:
            keep[name] = int(round(seconds))
    return keep


def record_start_times(node: int, times, firsts=None, sizes=None) -> None:
    """Keep how long each model took to start on ``node`` the last time, as
    its agent says, replacing what it said before: from the disk
    (``times``), downloading it first (``firsts``, when the agent sends
    them) and the GiB of its weights (``sizes``)."""
    if not isinstance(times, dict):
        return
    gib = _gib_by_name(sizes)
    keep = {(n, False): s for n, s in _seconds_by_name(times).items()}
    had = {(r.name, r.first): r for r in StartTime.query.filter_by(node=node)}
    if firsts is None:  # an older agent: what it said of first starts stays
        keep.update({k: r.seconds for k, r in had.items() if k[1]})
    else:
        keep.update({(n, True): s for n, s in _seconds_by_name(firsts).items()})
    for key, row in had.items():
        if key not in keep:
            db.session.delete(row)
    for key, seconds in keep.items():
        row = had.get(key)
        if row is None:
            row = StartTime(node=node, name=key[0], first=key[1])
            db.session.add(row)
        row.seconds = seconds
        row.gib = gib.get(key[0], row.gib)
    db.session.commit()


def _start_rows():
    try:
        return StartTime.query.all()
    except Exception:  # the table is not there yet (before the migration)
        db.session.rollback()
        return []


def _mean(values):
    return sum(values) / len(values)


def start_times() -> dict[str, int]:
    """For reservations: each model (lowercase) and the seconds it takes to
    start from the disk, the mean of the machines that have started it."""
    seen = {}
    for row in _start_rows():
        if not row.first:
            seen.setdefault(row.name.lower(), []).append(row.seconds)
    return {name: round(_mean(s)) for name, s in seen.items()}


#: Until the machines have started a few models: the seconds of a start from
#: the disk are LOAD_BASE plus LOAD_PER_GIB per GiB of weights (the order of
#: what was measured in November 2026), and a download DOWNLOAD_PER_GIB per
#: GiB (≈ 100 MB/s from the Sparks to Hugging Face, measured 14/11/2026).
LOAD_BASE = 120.0
LOAD_PER_GIB = 4.0
DOWNLOAD_PER_GIB = 11.0


def _load_line(points):
    """(base, per GiB) of the starts from the disk, by least squares over
    ``[(gib, seconds)]``, kept within sense; the defaults with fewer than
    three sizes to go by."""
    if len({g for g, _ in points}) < 3:
        return LOAD_BASE, LOAD_PER_GIB
    mg = _mean([g for g, _ in points])
    ms = _mean([s for _, s in points])
    var = sum((g - mg) ** 2 for g, _ in points)
    slope = sum((g - mg) * (s - ms) for g, s in points) / var
    slope = min(max(slope, 0.5), 30.0)
    base = min(max(ms - slope * mg, 20.0), 900.0)
    return base, slope


def _weights_gib(name: str, gb) -> float:
    """The GiB of the weights from the RAM a booking takes (the inverse of
    model_memory's rule: GGUF, ``org/repo:QUANT``, weights + 10 GB; vLLM,
    weights × 1.1 + 10 GB)."""
    if not isinstance(gb, (int, float)) or gb <= 10:
        return 0.0
    weights_gb = gb - 10 if ":" in name else (gb - 10) / 1.1
    return weights_gb * 1e9 / 2**30


def start_estimates(models) -> dict[str, tuple[int, bool]]:
    """For reservations: for each ``(name, gb, cached)``, the seconds its
    start will take and whether that was measured. Measured: the mean of
    the machines' last start of that model, from the disk when it is
    downloaded or downloading it when it is not. Otherwise worked out from
    the size of its weights: the line through the starts measured, plus the
    download at the speed the first starts measured."""
    load, first, size = {}, {}, {}
    for row in _start_rows():
        key = row.name.lower()
        (first if row.first else load).setdefault(key, []).append(row.seconds)
        if row.gib:
            size[key] = row.gib
    load = {k: _mean(v) for k, v in load.items()}
    first = {k: _mean(v) for k, v in first.items()}
    base, per_gib = _load_line([(size[k], s) for k, s in load.items() if k in size])
    rates = sorted(
        (s - min(load.get(k, base + per_gib * size[k]), s)) / size[k]
        for k, s in first.items()
        if size.get(k, 0) >= 1
    )
    download = rates[len(rates) // 2] if rates else DOWNLOAD_PER_GIB
    download = min(max(download, 1.0), 300.0)
    out = {}
    for name, gb, cached in models:
        key = str(name).lower()
        if cached and key in load:
            out[key] = (round(load[key]), True)
            continue
        if not cached and key in first:
            out[key] = (round(first[key]), True)
            continue
        gib = size.get(key) or _weights_gib(key, gb)
        if not gib:
            continue
        seconds = load.get(key, base + per_gib * gib)
        if not cached:
            seconds += download * gib
        out[key] = (round(seconds), False)
    return out


def cached_names() -> dict[str, list[int]]:
    """For reservations: the models the machines have downloaded, spelt as
    they are, and where."""
    return cached_by_node(lower=False)


def saved_folder(reservation_id: int) -> str:
    """Where the agent keeps a session's home, inside its owner's storage."""
    return f"past-sessions/session-{int(reservation_id)}"


def _quiet(query):
    """Run ``query()``; before the migration the tables are not there."""
    try:
        return query()
    except Exception:
        db.session.rollback()
        return None


def saved_ids(ids) -> set[int]:
    """Which of these sessions were kept in storage."""
    ids = list(ids)
    if not ids:
        return set()
    rows = _quiet(
        lambda: SavedSession.query.filter(SavedSession.reservation_id.in_(ids)).all()
    )
    return {row.reservation_id for row in rows or []}


def resumed_from(reservation_id: int):
    """The session a booking continues, None if it starts afresh."""
    row = _quiet(lambda: db.session.get(SessionResume, reservation_id))
    return row.from_id if row else None


def continue_window(old, now):
    """(start, end) in UTC for continuing ``old`` at ``now``: from this
    minute for as long as ``old`` lasted (whole minutes, half an hour at
    least)."""
    from datetime import timedelta

    start = now.replace(second=0, microsecond=0)
    lasted = max((old.end - old.start).total_seconds(), 1)
    minutes = max(30, -(-int(lasted) // 60))
    return start, start + timedelta(minutes=minutes)


def _bounded(value, low: int, high: int):
    """An int the agent sent, within bounds; None if it is not a number."""
    if isinstance(value, bool):
        return None
    try:
        return max(low, min(high, int(value)))
    except (TypeError, ValueError):
        return None


def utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


#: How long what an agent said about a session holds.
FRESH_SECONDS = 60


def _fresh(row) -> bool:
    return (
        row is not None and (utcnow() - row.updated_at).total_seconds() < FRESH_SECONDS
    )


#: The room a notebook keeps over what it uses when it is given less memory:
#: a tenth more, and two GB.
FLOOR_HEADROOM = 1.1
FLOOR_SPARE_GB = 2


def _used_mb(row):
    """MiB a notebook uses in RAM and on the GPU; None if not known."""
    if row is None or row.memory_used_mb is None:
        return None
    return row.memory_used_mb + (row.gpu_memory_mb or 0)


def memory_floor(reservation):
    """The least memory a running notebook can be given now (reservations
    asks it before a booking that is on gets less): what it uses, in RAM and
    on the GPU, with some room. (None, None) while its machine has not said
    lately what it uses, so it does not get less blindly."""
    row = db.session.get(LabSession, reservation.id)
    used = _used_mb(row) if _fresh(row) else None
    if used is None:
        return None, None
    return math.ceil(used / 1024 * FLOOR_HEADROOM) + FLOOR_SPARE_GB, None


#: The images an agent may report, and the most characters of each.
IMAGE_KIND = re.compile(r"^[a-z][a-z0-9_]{0,19}$")
IMAGE_KINDS_MAX = 10


def record_images(node: int, images) -> None:
    """Keep the images the agent of ``node`` runs, as it lists them now."""
    if not isinstance(images, dict):
        return
    kept = {}
    for kind, image in list(images.items())[:IMAGE_KINDS_MAX]:
        text = "".join(ch for ch in str(image or "") if ch.isprintable()).strip()
        if isinstance(kind, str) and IMAGE_KIND.match(kind) and text:
            kept[kind] = text[:300]
    now = utcnow()
    for row in NodeImage.query.filter_by(node=node).all():
        if row.kind not in kept:
            db.session.delete(row)
    for kind, image in kept.items():
        row = db.session.get(NodeImage, (node, kind))
        if row is None:
            db.session.add(NodeImage(node=node, kind=kind, image=image, seen_at=now))
        else:
            row.image, row.seen_at = image, now
    db.session.commit()


def installs_of(node: int) -> list[ModelInstall]:
    """What ``node`` is installing, or could not, as its agent last said."""
    return (
        _quiet(
            lambda: ModelInstall.query.filter_by(node=node)
            .order_by(ModelInstall.name)
            .all()
        )
        or []
    )


def images_of(node: int) -> list[NodeImage]:
    """The images ``node`` runs sessions with, as its agent last said."""
    return (
        _quiet(
            lambda: NodeImage.query.filter_by(node=node).order_by(NodeImage.kind).all()
        )
        or []
    )


# -- the model servers of each machine and what they can serve -------------

RUNTIME_NAME = re.compile(r"^[a-z][a-z0-9_-]{0,39}$")
RUNTIMES_MAX = 10
#: The most characters of a runtime's capabilities, as JSON.
CAPABILITIES_MAX = 400_000


def _text(value, size: int) -> str:
    return "".join(ch for ch in str(value or "") if ch.isprintable()).strip()[:size]


def record_runtimes(node: int, runtimes) -> None:
    """Keep the runtimes the agent of ``node`` lists, in its order. Their
    capabilities come when they change: a runtime said without them keeps
    the ones it had."""
    if not isinstance(runtimes, list):
        return
    kept = {}
    for position, entry in enumerate(runtimes[:RUNTIMES_MAX]):
        if not isinstance(entry, dict):
            continue
        name = entry.get("name")
        if not isinstance(name, str) or not RUNTIME_NAME.match(name) or name in kept:
            continue
        caps = entry.get("capabilities")
        text = json.dumps(caps) if isinstance(caps, dict) else None
        kept[name] = {
            "position": position,
            "family": _text(entry.get("family"), 20),
            "serves": _text(entry.get("serves"), 20),
            "label": _text(entry.get("label"), 100),
            "image": _text(entry.get("image"), 300),
            "version": _text(entry.get("version"), 60) or None,
            "capabilities": text if text and len(text) <= CAPABILITIES_MAX else None,
        }
    now = utcnow()
    for row in NodeRuntime.query.filter_by(node=node).all():
        if row.name not in kept:
            db.session.delete(row)
    for name, values in kept.items():
        row = db.session.get(NodeRuntime, (node, name))
        if row is None:
            row = NodeRuntime(node=node, name=name)
            db.session.add(row)
        caps = values.pop("capabilities")
        for key, value in values.items():
            setattr(row, key, value)
        if caps is not None:
            row.capabilities = caps
        row.seen_at = now
    db.session.commit()


def runtimes_of(node: int) -> list[dict]:
    """The runtimes of ``node`` in the order its agent tries them, each as
    modelspec reads them (``capabilities``: None until known)."""
    rows = (
        _quiet(
            lambda: NodeRuntime.query.filter_by(node=node)
            .order_by(NodeRuntime.position)
            .all()
        )
        or []
    )
    out = []
    for row in rows:
        try:
            caps = json.loads(row.capabilities) if row.capabilities else None
        except ValueError:
            caps = None
        out.append(
            {
                "name": row.name,
                "family": row.family,
                "serves": row.serves,
                "label": row.label,
                "image": row.image,
                "capabilities": caps if isinstance(caps, dict) else None,
            }
        )
    return out


INSTALL_STATES = ("checking", "copying", "downloading", "failed", "unsupported")


def record_installs(node: int, installing) -> None:
    """Keep what the agent of ``node`` says it is installing, or could not,
    replacing what it said before."""
    if not isinstance(installing, dict):
        return
    kept = {}
    for name, state in list(installing.items())[:200]:
        if not isinstance(name, str) or not HF_NAME.match(name):
            continue
        if not isinstance(state, dict) or state.get("state") not in INSTALL_STATES:
            continue
        kept[name] = state
    now = utcnow()
    for row in ModelInstall.query.filter_by(node=node).all():
        if row.name not in kept:
            db.session.delete(row)
    for name, state in kept.items():
        row = db.session.get(ModelInstall, (node, name))
        if row is None:
            row = ModelInstall(node=node, name=name)
            db.session.add(row)
        row.state = state["state"]
        row.done = _bounded(state.get("done"), 0, 2**50) or 0
        row.total = _bounded(state.get("total"), 0, 2**50) or 0
        row.source = _text(state.get("source"), 100)
        row.error = _text(state.get("error"), 300)
        row.seen_at = now
    db.session.commit()


#: How far ahead the models of bookings are installed on the machines.
PREFETCH_DAYS = 14
DESIRED_MAX = 300


def desired_models(now=None) -> list[str]:
    """The models every machine should have on its disk: those of the
    bookings not over yet (the soonest first), then those any machine has,
    so that any of them can start a model without waiting for it."""
    from splent_io.splent_feature_reservations.models import (
        LIVE,
        MODE_MODEL,
        Reservation,
    )

    now = now or utcnow()
    booked = (
        _quiet(
            lambda: Reservation.query.filter(
                Reservation.status.in_(LIVE),
                Reservation.mode == MODE_MODEL,
                Reservation.end > now,
                Reservation.start < now + timedelta(days=PREFETCH_DAYS),
            )
            .order_by(Reservation.start, Reservation.id)
            .all()
        )
        or []
    )
    out, seen = [], set()
    names = [r.model for r in booked] + sorted(
        cached_by_node(lower=False), key=str.lower
    )
    for name in names:
        if name and HF_NAME.match(name) and name.lower() not in seen:
            seen.add(name.lower())
            out.append(name)
    return out[:DESIRED_MAX]


#: What the Hub says of a model, kept a while: (until, facts or None).
_facts_said = {}
_facts_lock = threading.Lock()
FACTS_SECONDS = 6 * 3600
FACTS_RETRY_SECONDS = 300


def _modelspec():
    from splent_io.splent_feature_lab_sessions.agent import modelspec

    return modelspec


def model_facts(name: str):
    """What model ``name`` is (its format, architecture...), read from the
    Hub as the machines will install it; {"missing": why} when the Hub has
    nothing of it a machine could serve, None when it cannot be told now."""
    key = name.lower()
    now = time.monotonic()
    with _facts_lock:
        said = _facts_said.get(key)
    if said and said[0] > now:
        return said[1]
    spec = _modelspec()
    token = current_app.config.get("LAB_SESSIONS_HF_TOKEN", "") or ""
    try:
        facts, keep = spec.facts_on_hub(name, token, timeout=10), FACTS_SECONDS
    except LookupError as e:
        facts, keep = {"missing": str(e)}, FACTS_SECONDS
    except Exception:
        current_app.logger.info("the Hub could not say what %s is", name, exc_info=True)
        facts, keep = None, FACTS_RETRY_SECONDS
    with _facts_lock:
        if len(_facts_said) > 500:
            _facts_said.clear()
        _facts_said[key] = (now + keep, facts)
    return facts


def servable_nodes(name: str):
    """The machines whose runtimes can serve model ``name``, and why the
    others cannot: ``(set, why)``; ``(None, "")`` when it cannot be told
    (no machine has said its runtimes yet, or the Hub cannot say). A
    machine that has not said its runtimes, or whose runtimes have not read
    what they serve yet, counts as able."""
    from splent_io.splent_feature_reservations.services import node_names

    nodes = range(1, len(node_names()) + 1)
    by_node = {n: runtimes_of(n) for n in nodes}
    if not any(by_node.values()):
        return None, ""
    facts = model_facts(name)
    if facts is None:
        return None, ""
    if "missing" in facts:
        return set(), facts["missing"]
    spec = _modelspec()
    able, why = set(), []
    for node, runtimes in by_node.items():
        if not runtimes:
            able.add(node)
            continue
        runtime, reason = spec.choose(runtimes, facts)
        if runtime is not None:
            able.add(node)
        elif reason and reason not in why:
            why.append(reason)
    return able, "; ".join(why)


def is_embedding(model: str | None) -> bool:
    """Whether a model turns text into vectors (it answers /v1/embeddings,
    there is nothing to chat with). Goes by the name, as embedding models
    are called: Qwen3-Embedding, nomic-embed-text, e5-embed..."""
    return "embed" in (model or "").lower()


def ports(reservation_id: int) -> tuple[int, int]:
    """(model port, console port) of a booking on its machine."""
    offset = reservation_id % PORT_SPAN
    return MODEL_PORT_BASE + offset, CONSOLE_PORT_BASE + offset


def _secret(purpose: str, reservation_id: int) -> str:
    key = str(current_app.config.get("SECRET_KEY") or "").encode()
    message = f"lab_sessions:{purpose}:{reservation_id}".encode()
    return hmac.new(key, message, hashlib.sha1).hexdigest()


def api_key(reservation_id: int) -> str:
    """The key its owner calls the model with, valid while the booking is on."""
    return f"sk-spark-{reservation_id}-{_secret('api', reservation_id)}"


def console_token(reservation_id: int) -> str:
    """What the gateway shows the console; its owner never sees it."""
    return _secret("console", reservation_id)


def lab_key(reservation_id: int) -> str:
    """The key its owner opens the console with from outside the browser
    (VS Code's Jupyter extension, as ``?token=`` in the server's address),
    valid while the booking is on. Not the API key: that one is handed
    around to call the model, and this one opens a terminal."""
    return f"spark-lab-{reservation_id}-{_secret('lab', reservation_id)}"


def booking_of_lab_key(key: str):
    """The booking id a console key belongs to, None if it is not one."""
    match = LAB_KEY.match((key or "").strip())
    if not match:
        return None
    reservation_id = int(match.group(1))
    if not hmac.compare_digest(match.group(2), _secret("lab", reservation_id)):
        return None
    return reservation_id


def key_in(uri: str, authorization: str):
    """The key a request to a console brings, if any: in its Authorization
    (``token <key>``, as Jupyter clients send it, or ``Bearer <key>``) or
    as ``token`` in its query (their websockets). None without one."""
    scheme, _, value = (authorization or "").partition(" ")
    if scheme.lower() in ("token", "bearer") and value.strip():
        return value.strip()
    found = parse_qs(urlsplit(uri or "").query).get("token")
    return found[0] if found else None


def booking_of_key(key: str):
    """The booking id an API key belongs to, None if it is not one of ours."""
    match = API_KEY.match((key or "").strip())
    if not match:
        return None
    reservation_id = int(match.group(1))
    if not hmac.compare_digest(match.group(2), _secret("api", reservation_id)):
        return None
    return reservation_id


def node_address(node: int) -> str | None:
    raw = str(current_app.config.get("LAB_SESSIONS_NODE_ADDRESSES") or "")
    addresses = [a.strip() for a in raw.split(",") if a.strip()]
    return addresses[node - 1] if 1 <= node <= len(addresses) else None


def machine_gb() -> int:
    try:
        return max(1, int(current_app.config.get("LAB_SESSIONS_MACHINE_GB") or 128))
    except (TypeError, ValueError):
        return 128


def _storage_account(user):
    """(username, uid) of the person's folder, (None, None) without one."""
    try:
        from splent_io.splent_feature_lab_storage.models import StorageAccount
    except ImportError:
        return None, None
    account = StorageAccount.query.filter_by(user_id=user.id).first()
    if account is None or not account.is_ready or account.uid is None:
        return None, None
    return account.username, account.uid


def _username(user) -> str:
    name = re.sub(r"[^a-z0-9]", "", (user.email or "").split("@")[0].lower())
    return (name or "user")[:24]


#: Other features' additions to a session (register_shared_folders).
_shared_sources: list = []


def register_shared_folders(source):
    """Let another feature share folders with sessions: ``source(r)`` gives,
    for the booking ``r``, a list of {"name", "path", "label"}: mounted
    read only as ~/groups/<name> from ``path`` on the booking's machine
    (where the machine's SPARK_SESSIONS_SHARED_ROOTS allows it), and shown
    on the session page with ``label``. A source that fails is left out."""
    if all(s is not source for s in _shared_sources):
        _shared_sources.append(source)


def remove_shared_folders(source):
    _shared_sources[:] = [s for s in _shared_sources if s is not source]


def shared_folders(r) -> list[dict]:
    """What the sources share with the booking ``r``: each name once."""
    out, names = [], set()
    for source in list(_shared_sources):
        try:
            items = source(r) or []
        except Exception:
            current_app.logger.exception("a shared-folders source failed")
            continue
        for item in items:
            name = str(item.get("name") or "")
            path = str(item.get("path") or "")
            if not name or not path or name in names:
                continue
            names.add(name)
            out.append({"name": name, "path": path, "label": item.get("label") or name})
    return out


# -- helpers in the lab ------------------------------------------------------

#: The name a helper goes by: the agent's module for it, helpers/<name>.py.
HELPER_NAME = re.compile(r"^[a-z][a-z0-9_]{0,30}$")


class LabHelper(NamedTuple):
    wanted: object
    record: object
    state: object


#: Other features' helpers in a session's lab (register_lab_helper).
_lab_helpers: dict[str, LabHelper] = {}


def register_lab_helper(name, wanted, record, state=None):
    """Let another feature run a helper in sessions' labs: a program that
    the machines' agent knows as ``name`` (a module of its helpers folder,
    installed with it; see the agent) and runs in a lab as its owner.

    ``wanted(r)`` says whether it should run in the lab of the booking
    ``r``: an int that changes each time it should start anew (when its
    owner asked for it, in seconds, say) or None for not at all. The agent
    starts it, and stops it once that is None again or the session ends.
    What the agent says of it, a dict with "state", "detail" and "for" (the
    int it was started for), reaches ``record(reservation_id, said)`` with
    each of its reports, before the report is committed. ``state(r)``, if
    given, is what the session page gets of it with its live state, as
    ``helpers[name]``: the page sends that state to the document in a
    ``lab-session-state`` event each time it reads it. A callback that
    fails is logged and left out."""
    if not HELPER_NAME.match(name or ""):
        raise ValueError(f"not a helper name: {name!r}")
    _lab_helpers[name] = LabHelper(wanted, record, state)


def remove_lab_helper(name):
    _lab_helpers.pop(name, None)


def helper_asks(r) -> dict:
    """What the agent is told to run in the lab of the booking ``r``:
    {name: the int it runs for}, without the helpers not wanted there."""
    out = {}
    for name, helper in list(_lab_helpers.items()):
        try:
            ask = helper.wanted(r)
        except Exception:
            current_app.logger.exception("lab helper %s: wanted failed", name)
            continue
        if ask is not None and not isinstance(ask, bool):
            out[name] = int(ask)
    return out


def record_helpers(reservation_id: int, said) -> None:
    """Hand each helper what the agent says of it in one session's report."""
    if not isinstance(said, dict):
        return
    for name, part in said.items():
        helper = _lab_helpers.get(name)
        if helper is None or not isinstance(part, dict):
            continue
        try:
            helper.record(reservation_id, part)
        except Exception:
            current_app.logger.exception("lab helper %s: record failed", name)


def helper_states(r) -> dict:
    """What the session page gets of each helper, by name."""
    out = {}
    for name, helper in list(_lab_helpers.items()):
        if helper.state is None:
            continue
        try:
            out[name] = helper.state(r)
        except Exception:
            current_app.logger.exception("lab helper %s: state failed", name)
    return out


def session_of(user, reservation_id: int):
    """(the booking, whether it is on now) when ``user`` owns the booking
    ``reservation_id``; (None, False) otherwise. For the pages of a session
    that other features add."""
    from splent_io.splent_feature_reservations.models import Reservation

    reservation = db.session.get(Reservation, reservation_id)
    if reservation is None or user is None or reservation.user_id != user.id:
        return None, False
    now = utcnow()
    on = (
        reservation.status == "confirmed" and reservation.start <= now < reservation.end
    )
    return reservation, on


class LabSessionService(BaseService):
    def __init__(self):
        super().__init__(LabSessionRepository())

    # -- what should run --------------------------------------------------

    def on_now(self, now=None):
        """Confirmed bookings that are on right now, oldest first."""
        from splent_io.splent_feature_reservations.models import CONFIRMED, Reservation

        now = now or utcnow()
        return (
            Reservation.query.filter(
                Reservation.status == CONFIRMED,
                Reservation.start <= now,
                Reservation.end > now,
            )
            .order_by(Reservation.start, Reservation.id)
            .all()
        )

    def running_of(self, user, now=None):
        """The person's booking that is on now, None if there is none."""
        for r in self.on_now(now):
            if r.user_id == user.id:
                return r
        return None

    def history_of(self, user, now=None, limit=100):
        """The person's sessions, the one on now and the ones that are over,
        newest first: confirmed bookings that have started."""
        from splent_io.splent_feature_reservations.models import CONFIRMED, Reservation

        now = now or utcnow()
        return (
            Reservation.query.filter(
                Reservation.user_id == user.id,
                Reservation.status == CONFIRMED,
                Reservation.start <= now,
            )
            .order_by(Reservation.start.desc(), Reservation.id.desc())
            .limit(limit)
            .all()
        )

    def wanted(self, node: int, now=None) -> list[dict]:
        """What the agent of ``node`` should be running, one entry per booking.
        A booking runs on its first machine."""
        from splent_io.splent_feature_reservations.models import MODE_MODEL

        sessions = []
        on = [
            r
            for r in self.on_now(now)
            if r.node_list and r.node_list[0] == node and r.user is not None
        ]
        resumes = {
            row.reservation_id: row.from_id
            for row in _quiet(
                lambda: SessionResume.query.filter(
                    SessionResume.reservation_id.in_([r.id for r in on] or [0])
                ).all()
            )
            or []
        }
        here = {n for n, nodes in cached_by_node().items() if node in nodes}
        expected = start_estimates(
            [
                (r.model, r.memory_gb, r.model.lower() in here)
                for r in on
                if r.mode == MODE_MODEL and r.model
            ]
        )
        for r in on:
            username, uid = _storage_account(r.user)
            model = r.mode == MODE_MODEL
            model_port, console_port = ports(r.id)
            sessions.append(
                {
                    "id": r.id,
                    "mode": r.mode,
                    "model": r.model if model else None,
                    "memory_gb": int(r.memory_gb or 0),
                    "gpu_share": round(min(0.9, r.gb_per_node / machine_gb()), 3),
                    "user": username or _username(r.user),
                    "uid": uid,
                    "model_port": model_port if model else None,
                    "expected_start": expected.get((r.model or "").lower(), (None,))[0]
                    if model
                    else None,
                    "console_port": console_port,
                    "api_key": api_key(r.id) if model else None,
                    "console_token": console_token(r.id),
                    "until": r.end.replace(microsecond=0).isoformat() + "Z",
                    "restore": f"session-{resumes[r.id]}"
                    if r.id in resumes and uid
                    else None,
                    "shared": [
                        {"name": f["name"], "path": f["path"]}
                        for f in shared_folders(r)
                    ],
                    "helpers": helper_asks(r),
                }
            )
        return sessions

    # -- kept homes and continuing -----------------------------------------

    def record_saved(self, node: int, saved) -> int:
        """Note the sessions whose home the agent of ``node`` kept. Only
        bookings that ran on that machine count; returns how many."""
        from splent_io.splent_feature_reservations.models import Reservation

        kept = 0
        for item in saved[:100] if isinstance(saved, list) else []:
            try:
                reservation_id = int(item.get("id"))
            except (AttributeError, TypeError, ValueError):
                continue
            r = db.session.get(Reservation, reservation_id)
            if r is None or not r.node_list or r.node_list[0] != node:
                continue
            row = db.session.get(SavedSession, reservation_id)
            if row is None:
                db.session.add(
                    SavedSession(
                        reservation_id=reservation_id,
                        folder=saved_folder(reservation_id),
                        saved_at=utcnow(),
                    )
                )
            else:
                row.saved_at = utcnow()
            kept += 1
        db.session.commit()
        return kept

    def continue_session(self, old, user, now=None):
        """Book again what session ``old`` was, from now for as long as it
        lasted (half an hour at least), starting
        with the files kept from it. Returns (booking or None, [errors])."""
        from splent_framework.services.service_locator import service_proxy

        now = now or utcnow()
        start, end = continue_window(old, now)
        r, errors = service_proxy("ReservationService").book(
            user, old.model, old.memory_gb, old.mode, start, end, old.note or ""
        )
        if r is None:
            return None, errors
        db.session.add(SessionResume(reservation_id=r.id, from_id=old.id))
        db.session.commit()
        return r, []

    # -- what runs ---------------------------------------------------------

    def record(self, node: int, reports) -> int:
        """Store what the agent of ``node`` says; returns how many it kept.
        Reports about bookings not on that machine are ignored."""
        wanted = {s["id"]: s for s in self.wanted(node)}
        kept = 0
        for report in reports if isinstance(reports, list) else []:
            if not isinstance(report, dict):
                continue
            try:
                reservation_id = int(report.get("id"))
            except (TypeError, ValueError):
                continue
            if reservation_id not in wanted:
                continue
            row = db.session.get(LabSession, reservation_id)
            if row is None:
                row = LabSession(reservation_id=reservation_id, node=node)
                db.session.add(row)
            model_state = report.get("model")
            console_state = report.get("console")
            row.node = node
            row.model_state = (
                model_state
                if model_state in STATES and wanted[reservation_id]["model"]
                else None
            )
            row.console_state = console_state if console_state in STATES else STARTING
            detail = "".join(
                ch for ch in str(report.get("detail") or "") if ch.isprintable()
            )
            row.detail = detail[:300]
            row.progress = _bounded(report.get("progress"), 0, 99)
            row.eta = _bounded(report.get("eta"), 0, 24 * 3600)
            for name in ("memory_used_mb", "gpu_memory_mb", "memory_limit_mb"):
                setattr(row, name, _bounded(report.get(name), 0, 10**7))
            record_helpers(reservation_id, report.get("helpers"))
            row.updated_at = utcnow()
            kept += 1
        db.session.commit()
        return kept

    def state_of(self, reservation) -> dict:
        """What the session page shows: each part's state and the detail."""
        from splent_io.splent_feature_reservations.models import MODE_MODEL

        row = db.session.get(LabSession, reservation.id)
        model = reservation.mode == MODE_MODEL
        fresh = _fresh(row)
        used = _used_mb(row) if fresh and not model else None
        return {
            "model": (row.model_state or STARTING)
            if (model and fresh)
            else (STARTING if model else None),
            "console": row.console_state if fresh else STARTING,
            "detail": row.detail if fresh else "",
            "progress": row.progress if fresh else None,
            "eta": row.eta if fresh else None,
            "seen": fresh,
            "used_gb": None if used is None else round(used / 1024, 1),
            "helpers": helper_states(reservation),
        }

    # -- the gateway -------------------------------------------------------

    def gate(self, uri: str, user, authorization: str):
        """(status, upstream, authorization to send) for one request the
        gateway is about to forward. 401 without a session or key, 403 when
        it is not yours or not on now, 409 while the part is not ready."""
        from splent_io.splent_feature_reservations.models import MODE_MODEL

        uri = uri or ""
        match = CONSOLE_PATH.match(uri)
        if match:
            console_id = int(match.group(1))
            if booking_of_lab_key(key_in(uri, authorization)) == console_id:
                # From outside the browser: the key of this very console.
                reservation = self._on_now_by_id(console_id)
                if reservation is None:
                    return 403, None, None
            else:
                # The browser, by its owner's session. Whatever else it
                # brings as a credential is not a key and changes nothing:
                # JupyterLab sends the console's own token (its page
                # carries it) as "Authorization: token ..." on every call.
                if user is None or not user.is_authenticated:
                    return 401, None, None
                reservation = self._on_now_by_id(console_id)
                if reservation is None or reservation.user_id != user.id:
                    return 403, None, None
            if self.state_of(reservation)["console"] != READY:
                return 409, None, None
            address = node_address(reservation.node_list[0])
            if address is None:
                return 403, None, None
            self.mark_used(reservation.id)
            return (
                200,
                f"{address}:{ports(reservation.id)[1]}",
                f"token {console_token(reservation.id)}",
            )

        if uri == "/v1" or uri.startswith("/v1/"):
            scheme, _, key = (authorization or "").partition(" ")
            reservation_id = booking_of_key(key) if scheme.lower() == "bearer" else None
            if reservation_id is None:
                return 401, None, None
            reservation = self._on_now_by_id(reservation_id)
            if reservation is None or reservation.mode != MODE_MODEL:
                return 403, None, None
            if self.state_of(reservation)["model"] != READY:
                return 409, None, None
            address = node_address(reservation.node_list[0])
            if address is None:
                return 403, None, None
            self.mark_used(reservation.id)
            return (
                200,
                f"{address}:{ports(reservation.id)[0]}",
                f"Bearer {api_key(reservation.id)}",
            )

        return 404, None, None

    def _on_now_by_id(self, reservation_id: int):
        """The booking that is on now, None if it is not or its owner's
        account has been switched off: its keys stop with the account."""
        for r in self.on_now():
            if r.id == reservation_id:
                return None if r.user is None or r.user.is_disabled else r
        return None

    # -- telling the owner -------------------------------------------------

    def notify(self, node: int, now=None) -> list[tuple[str, int]]:
        """Tell the owners of the bookings on ``node`` what they should know:
        that what they booked is ready, and that it is about to end. Each is
        told once (once per end, for the ending), whatever the number of
        portal workers. Returns what was told, as (what, booking id)."""
        from splent_io.splent_feature_reservations.models import MODE_MODEL

        now = now or utcnow()
        warn = timedelta(
            minutes=int(
                current_app.config.get("RESERVATIONS_EXTEND_WARN_MINUTES", 15) or 0
            )
        )
        told = []
        on = [
            r
            for r in self.on_now(now)
            if r.node_list and r.node_list[0] == node and r.user is not None
        ]
        for r in on:
            row = db.session.get(LabSession, r.id)
            if row is None:
                continue
            fresh = (now - row.updated_at).total_seconds() < 60
            ready = (
                row.model_state == READY
                if r.mode == MODE_MODEL
                else row.console_state == READY
            )
            if (
                fresh
                and ready
                and row.ready_told_at is None
                and _claim(r.id, LabSession.ready_told_at.is_(None), ready_told_at=now)
            ):
                _announce("session_ready", reservation=r)
                told.append(("ready", r.id))
            left = r.end - now
            if (
                warn
                and timedelta(0) < left <= warn
                and r.end - r.start >= 2 * warn
                and row.ending_told_for != r.end
                and _claim(
                    r.id,
                    db.or_(
                        LabSession.ending_told_for.is_(None),
                        LabSession.ending_told_for != r.end,
                    ),
                    ending_told_for=r.end,
                )
            ):
                _announce(
                    "session_ending",
                    reservation=r,
                    minutes=max(1, round(left.total_seconds() / 60)),
                    options=_extensions(r),
                )
                told.append(("ending", r.id))
        return told

    def mark_used(self, reservation_id: int) -> None:
        """Note that the owner of ``reservation_id`` went in, the first time."""
        if reservation_id in _USED:
            return
        try:
            LabSession.query.filter(
                LabSession.reservation_id == reservation_id,
                LabSession.used_at.is_(None),
            ).update({"used_at": utcnow()}, synchronize_session=False)
            db.session.commit()
            _USED.add(reservation_id)
        except Exception:
            db.session.rollback()
            current_app.logger.exception(
                "could not note session %s used", reservation_id
            )


#: Bookings this worker already noted as used: the gate is asked for every
#: request, the database only once.
_USED: set[int] = set()


def _claim(reservation_id: int, unclaimed, **values) -> bool:
    """Set ``values`` on the session of ``reservation_id`` if ``unclaimed``
    still holds. Only one worker wins; True for it."""
    won = LabSession.query.filter(
        LabSession.reservation_id == reservation_id, unclaimed
    ).update(values, synchronize_session=False)
    db.session.commit()
    return won == 1


def _extensions(r) -> list[tuple[int, datetime]]:
    """What ``r`` can still be extended by, each step with its new end."""
    from splent_framework.services.service_locator import service_proxy

    try:
        steps = service_proxy("ReservationService").extension_options(r, r.user)
    except Exception:
        current_app.logger.exception("extension options of %s", r.id)
        return []
    return [(step, r.end + timedelta(minutes=step)) for step in steps]


def _announce(name: str, **kwargs) -> None:
    """Send signal ``name``; a receiver that fails changes nothing here."""
    from splent_io.splent_feature_lab_sessions import signals

    try:
        getattr(signals, name).send(current_app._get_current_object(), **kwargs)
    except Exception:
        current_app.logger.exception("%s receiver failed", name)


__all__ = [
    "FAILED",
    "READY",
    "STARTING",
    "LabSessionService",
    "api_key",
    "booking_of_key",
    "console_token",
    "helper_asks",
    "helper_states",
    "ports",
    "record_helpers",
    "register_lab_helper",
    "register_shared_folders",
    "remove_lab_helper",
    "remove_shared_folders",
    "session_of",
    "shared_folders",
]


# -- incidents -------------------------------------------------------------

#: How many incidents one report may bring, and how long they are kept.
INCIDENTS_PER_REPORT = 20
INCIDENT_DAYS = 90
INCIDENT_DETAIL = 8000


def _printable(value, size: int, lines: bool = False) -> str:
    keep = ("\n", "\t") if lines else ()
    text = "".join(ch for ch in str(value or "") if ch.isprintable() or ch in keep)
    return text[-size:] if lines else text[:size]


def record_incidents(node: int, problems) -> int:
    """Keep what went wrong on ``node``, as its agent lists it: each a dict
    with kind, summary and, if any, detail (the last lines of a log), id
    (the booking) and model. Returns how many it kept; drops the old ones."""
    from splent_io.splent_feature_reservations.models import Reservation

    if not isinstance(problems, list):
        return 0
    kept = []
    for problem in problems[:INCIDENTS_PER_REPORT]:
        if not isinstance(problem, dict) or problem.get("kind") not in INCIDENT_KINDS:
            continue
        reservation_id = _bounded(problem.get("id"), 0, 2**31 - 1) or None
        booking = (
            db.session.get(Reservation, reservation_id) if reservation_id else None
        )
        model = _printable(problem.get("model"), 200) or (
            booking.model if booking else ""
        )
        incident = LabIncident(
            node=node,
            kind=problem["kind"],
            reservation_id=reservation_id,
            email=booking.user.email if booking and booking.user else None,
            model=model or None,
            summary=_printable(problem.get("summary"), 300),
            detail=_printable(problem.get("detail"), INCIDENT_DETAIL, lines=True),
        )
        db.session.add(incident)
        kept.append(incident)
    if kept:
        LabIncident.query.filter(
            LabIncident.at < utcnow() - timedelta(days=INCIDENT_DAYS)
        ).delete(synchronize_session=False)
    db.session.commit()
    if kept:
        _announce_incidents(kept)
    return len(kept)


def _announce_incidents(kept):
    """Tell whoever listens (a mail to the administrators) what went wrong.
    A receiver that fails never loses the incidents."""
    from flask import current_app

    from splent_io.splent_feature_lab_sessions.signals import lab_incident

    try:
        lab_incident.send(current_app._get_current_object(), incidents=kept)
    except Exception:
        current_app.logger.exception("lab-incident receiver failed")


def incidents(limit: int = 500) -> list[LabIncident]:
    return (
        LabIncident.query.order_by(LabIncident.at.desc(), LabIncident.id.desc())
        .limit(limit)
        .all()
    )


def unreviewed_incidents() -> int:
    return (
        _quiet(LabIncident.query.filter(LabIncident.reviewed_at.is_(None)).count) or 0
    )


def review_incidents() -> int:
    """Mark every incident not looked at yet as looked at."""
    done = LabIncident.query.filter(LabIncident.reviewed_at.is_(None)).update(
        {LabIncident.reviewed_at: utcnow()}, synchronize_session=False
    )
    db.session.commit()
    return done
