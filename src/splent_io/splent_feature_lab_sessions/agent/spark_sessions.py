#!/usr/bin/env python3
"""spark-sessions: runs on a machine what the portal says its bookings need.

Standard library only, so it is copied as it is to each machine (it runs as
root: it drives Docker). Every SPARK_SESSIONS_INTERVAL seconds (default 10)
it posts to the portal how each session is doing and gets back the sessions
that should be running on this machine. For each one it keeps two
containers, labelled ``spark.session=<id>``:

* ``spark-s<id>-model``: the booked model's server (model bookings only),
  with the booking's API key, on the model as installed in the shared
  cache /var/lib/spark-models. Which server is not decided here by name:
  runtimes.json, beside this file, lists the runtimes (vLLM, llama.cpp:
  images pinned by digest) and the options some models need, as data; the
  agent reads from each image what it can serve (its capabilities) and
  runs a model on the first that can (modelspec.py, also beside this file,
  shared with the portal). A model no runtime here can serve fails at once,
  saying why, before anything is downloaded. All answer the same OpenAI
  API on the same port.

Models are installed before they are served, and on every machine: the
portal sends the models it wants on the disks (those booked, and those any
machine has), and the agent installs them one at a time, the ones a session
waits for first: copied from another machine that has them, over the
machines' own link (SPARK_SESSIONS_LINK, this machine's address on it, and
SPARK_SESSIONS_PEERS, the others'), or else downloaded from the Hugging
Face Hub. The agent serves its installed models to the other machines on
that link (SPARK_SESSIONS_PEER_PORT, default 18765), with the agent token.
* ``spark-s<id>-lab``: JupyterLab for the owner, as the owner's uid, at
  ``/console/<id>/``. ~/storage is the owner's folder in /warehouse/home (it
  stays), ~/models-readonly the shared cache; the rest of the home lives
  in /var/lib/spark-sessions/<id>. When the session is over that home is
  kept, as the owner, in ~/storage/past-sessions/session-<id> as one
  archive, home.tar (one file written in one go runs at the network's
  speed; thousands of small files would each wait for it), and then
  deleted, never before the archive is whole: a try that fails is made
  again later. Python environments (venv, conda) go in last, whole or not
  at all, with the room the work leaves; the trash is not kept. A session
  that continues an earlier one starts with its archive unpacked in its
  home. The lab also runs the helpers the portal asks for (see HELPERS),
  as the owner: programs other features of the portal add, installed on
  the machine beside this agent; they are stopped when the portal says so
  and before the lab goes.
  Its memory is the booking's for code (16 GB beside a model) and follows
  the booking when the portal changes it while the lab runs; what the lab
  uses, in RAM and on the GPU, goes with its report.

Both listen only on SPARK_SESSIONS_ADDRESS (the WireGuard address the
portal's gateway reaches): nobody gets to them but through the portal.
Containers of sessions that are no longer wanted are removed, and so is
anything left past the end of its booking even if the portal cannot be
reached.

Configuration: /etc/spark-agent.env (SPARK_AGENT_NODE, SPARK_AGENT_URL,
SPARK_AGENT_TOKEN, shared with spark-agent) and /etc/spark-sessions.env
(SPARK_SESSIONS_ADDRESS and, optionally, HF_TOKEN for gated models,
SPARK_SESSIONS_MAX_MODEL_LEN, the images (SPARK_SESSIONS_LAB_IMAGE, and
in place of a runtime's pinned one the variable runtimes.json names for
it), SPARK_SESSIONS_TZ, default
Europe/Madrid: the clock the containers show), SPARK_SESSIONS_SHARED_ROOTS
(the folders under which a group's data may be, comma separated: what the
portal asks to share is mounted read only in ~/groups only if it is an
existing folder under one of them; empty, nothing is),
SPARK_SESSIONS_SAVE_GB and SPARK_SESSIONS_SAVE_FILE_GB (how much of a home
is kept, default 10 and 2), SPARK_SESSIONS_SAVE_HOURS (how long one try
to keep it may take, default 2) and SPARK_SESSIONS_HELPERS (the helpers'
folder, default /opt/spark-sessions/helpers). Secrets reach the
containers through 0600 env files, never through the command line.
"""

import hashlib
import hmac
import http.server
import importlib.util
import json
import os
import pwd
import re
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import threading
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone

VERSION = "2.0.1"
ROOT = "/var/lib/spark-sessions"
MODELS = "/var/lib/spark-models"
STORAGE = "/warehouse/home"
CGROUP = "/sys/fs/cgroup"
GIB = 2**30
LABEL = "spark.session"
NOBODY_UID = 2999
PAST = "past-sessions"
#: What vLLM builds for the GB10 the first time a model starts (torch.compile
#: graphs, Triton and CUDA kernels, FlashInfer tunings), kept on the
#: machine's disk under MODELS/compile-cache: the next start of that model
#: finds it done.
COMPILE_CACHES = (
    ("vllm", "/root/.cache/vllm"),
    ("triton", "/root/.triton"),
    ("nv", "/root/.nv"),
    ("flashinfer", "/root/.cache/flashinfer"),
    ("inductor", "/tmp/torchinductor_root"),
)
#: What is not worth keeping from a home: caches the next session rebuilds.
NOT_SAVED = {".cache", "__pycache__", ".ipynb_checkpoints", ".triton", ".nv"}
#: The top of the home: the links the session makes again.
NOT_SAVED_TOP = {"storage", "models-readonly", "models", "groups"}
#: Folders of the home, by path, not worth keeping: what was thrown away.
NOT_SAVED_PATHS = {".local/share/Trash"}
#: The archive a home is kept as, in its session's folder in storage.
ARCHIVE = "home.tar"
#: A home that could not be kept is never deleted: its files stay on the
#: machine and it is tried again after SAVE_RETRY seconds times the tries
#: so far; after SAVE_TRIES tries its
#: folder is set aside as <id>.unsaved for the admin. The tries so far, and
#: when the next one may start, are kept in SAVE_STATE in the folder.
SAVE_TRIES = 3
SAVE_RETRY = 30 * 60
SAVE_STATE = "save.json"
#: The name a shared folder takes in ~/groups.
SHARED_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,39}$")
#: At most this many shared folders in a session.
MAX_SHARED = 20
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
#: Helpers: programs that other features of the portal run in a session's
#: lab, as its owner, while the portal asks for them. Each is a module of
#: the HELPERS folder, <name>.py, that the feature ships and the machine's
#: admin installs (root's, written by nobody else: the agent loads it as
#: root). It gives the shell lines the agent runs in the lab:
#:   start(sid): runs it in lab ``sid`` (detached; what it says goes where
#:       LOOK reads it),
#:   LOOK: prints what it said and then, if it runs, a last line __running__,
#:   STOP: stops it and undoes what it did outside the lab (cheap, and
#:       harmless when it does not run: it is also run before a lab goes),
#: state(said, running) -> (state, detail): what the portal is told, and
#: optionally ENV: arguments for ``docker exec`` (such as ("-e", "X=1")).
#: The portal asks with ``helpers`` in a session: {name: an int that changes
#: each time it should start anew}; a helper left out is stopped.
HELPERS = "/opt/spark-sessions/helpers"
HELPER_NAME = re.compile(r"^[a-z][a-z0-9_]{0,30}$")
HELPER_PARTS = ("start", "LOOK", "STOP", "state")
RUNNING_MARK = "__running__"
PREFIX = re.compile(r"^\((?:APIServer|EngineCore)[^)]*\)\s*")


# -- pure parts (tested) ----------------------------------------------------


def _beside(name):
    """A module that ships beside this file: in /opt/spark-sessions on the
    machines, in the agent's folder of the portal's feature."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


#: What a model is and which runtime can serve it (shared with the portal).
modelspec = _beside("modelspec")
#: The runtimes and the rules, as data.
RUNTIMES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runtimes.json")

NAME = modelspec.NAME
SPLIT = modelspec.SPLIT
QUANT_AT_END = modelspec.QUANT_AT_END
WEIGHTS = modelspec.WEIGHTS
split_name = modelspec.split_name
gguf_tag = modelspec.gguf_tag


def repo_dir(repo, root=MODELS):
    return os.path.join(root, "hub", "models--" + repo.replace("/", "--"))


def snapshot_dir(repo, revision="", root=MODELS):
    """The folder of a repo's download at ``revision`` (main by default):
    what refs/ points at, else the first snapshot. None if there is none."""
    base = repo_dir(repo, root)
    try:
        with open(os.path.join(base, "refs", revision or "main")) as fh:
            commit = fh.read().strip()
        if commit and os.path.isdir(os.path.join(base, "snapshots", commit)):
            return os.path.join(base, "snapshots", commit)
    except OSError:
        pass
    if revision:
        return None
    try:
        snap = next(iter(sorted(os.listdir(os.path.join(base, "snapshots")))), None)
    except OSError:
        return None
    return os.path.join(base, "snapshots", snap) if snap else None


def files_in(folder):
    """Every file under ``folder``, as paths relative to it."""
    out = []
    for top, _dirs, files in os.walk(folder or ""):
        for f in files:
            out.append(os.path.relpath(os.path.join(top, f), folder))
    return sorted(out)


def gguf_files(folder, repo):
    """{tag: [its files]} of the GGUF quantisations whose files are all
    there (every part of a split one)."""
    return {
        tag: files
        for tag, files in modelspec.gguf_groups(files_in(folder), repo).items()
        if all(os.path.exists(os.path.join(folder, f)) for f in files)
    }


def indexed_files(snap):
    """The weights files a snapshot's model.safetensors.index.json names
    (none without one)."""
    try:
        with open(os.path.join(snap, "model.safetensors.index.json")) as fh:
            return set(json.load(fh).get("weight_map", {}).values())
    except (OSError, ValueError, AttributeError, TypeError):
        return set()


def has_weights(snap):
    """Whether a snapshot holds its model's weights: every file its index
    names, else some weights file. A start that failed before the weights
    (vLLM checks the model with config.json alone) leaves a snapshot
    without them: that model is not downloaded."""
    files = set(files_in(snap))
    named = indexed_files(snap)
    if named:
        return named <= files
    return any(f.endswith(WEIGHTS) for f in files)


def cached_models(root=MODELS):
    """The models whose download is complete in the shared cache, named as
    they are booked: ``org/model`` (a snapshot with its weights and no
    ``.incomplete`` blob), ``org/model@branch`` for other branches
    downloaded, and ``org/repo:QUANT`` for each GGUF quantisation with all
    its files."""
    hub = os.path.join(root, "hub")
    try:
        entries = sorted(os.listdir(hub))
    except OSError:
        return []
    out = []
    for entry in entries:
        if not entry.startswith("models--"):
            continue
        base = os.path.join(hub, entry)
        repo = entry[len("models--") :].replace("--", "/", 1)
        try:
            if not os.listdir(os.path.join(base, "snapshots")):
                continue
        except OSError:
            continue
        try:
            busy = any(
                n.endswith(".incomplete")
                for n in os.listdir(os.path.join(base, "blobs"))
            )
        except OSError:
            busy = False
        snap = snapshot_dir(repo, "", root)
        quants = gguf_files(snap, repo)
        # A GGUF repo is booked by quantisation; one that also has other
        # weights, by its name too.
        if not busy and has_weights(snap):
            out.append(repo)
        out.extend(f"{repo}:{tag}" for tag in sorted(quants))
        try:
            refs = sorted(os.listdir(os.path.join(base, "refs")))
        except OSError:
            refs = []
        for ref in refs:
            if ref != "main" and not busy and NAME.match(f"{repo}@{ref}"):
                at = snapshot_dir(repo, ref, root)
                if at and has_weights(at):
                    out.append(f"{repo}@{ref}")
    return out[:500]


def sessions_url(telemetry_url, node):
    """The portal's sessions endpoint, next to the telemetry one."""
    base = telemetry_url.split("/machines/api/telemetry")[0].rstrip("/")
    return f"{base}/sessions/api/node/{node}"


def parse_until(text):
    try:
        return datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ").replace(
            tzinfo=timezone.utc
        )
    except (TypeError, ValueError):
        return None


def still_on(sessions, now):
    """The sessions whose booking has not ended at ``now``."""
    out = []
    for s in sessions:
        until = parse_until(s.get("until"))
        if until is None or until > now:
            out.append(s)
    return out


def parse_ps(text):
    """{name: (session id, running?)} from
    docker ps -a --format '{{.Names}}\\t{{.Label "spark.session"}}\\t{{.State}}'."""
    found = {}
    for line in text.splitlines():
        cells = line.split("\t")
        if len(cells) >= 3 and cells[1].strip().isdigit():
            found[cells[0].strip()] = (int(cells[1]), cells[2].strip() == "running")
    return found


def names_of(session):
    """The containers a session should have."""
    names = [f"spark-s{session['id']}-lab"]
    if session.get("model"):
        names.append(f"spark-s{session['id']}-model")
    return names


def plan(wanted, present):
    """(names to remove, names to start): remove what no wanted session owns
    and what has stopped, start what is missing. A model server that stopped
    is not started again (it failed: the page says so)."""
    expected = {}
    for s in wanted:
        for name in names_of(s):
            expected[name] = s
    remove = sorted(n for n in present if n not in expected)
    start = []
    for name in expected:
        if name not in present:
            start.append(name)
        elif not present[name][1] and name.endswith("-lab"):
            remove.append(name)
            start.append(name)
    return remove, sorted(start)


#: Log lines that say nothing to the person waiting for the model.
NOISE = re.compile(r"unauthenticated requests to the HF Hub|set a HF_TOKEN", re.I)
#: pydantic's heading when a check fails (vLLM checks its settings that
#: way): what failed and why come on the lines after it.
INVALID = re.compile(r"\d+ validation errors? for (\w+)")
INVALID_KIND = re.compile(r"^(?:Value error|Assertion failed), ")


def invalid_reason(after):
    """Why a pydantic check failed, from the lines after its heading:
    ``Value error, <why> [type=...]`` (or a field's name, then ``<why>
    [type=...]``), up to pydantic's link."""
    parts = []
    for line in after[:4]:
        if line.startswith(("For further information", "File ", "Traceback")):
            break
        parts.append(INVALID_KIND.sub("", line.split(" [type=", 1)[0]).strip())
    return ": ".join(p for p in parts if p)


def last_words(log_text):
    """The line of a container's log worth showing: the last error, or the
    last line. When the error is pydantic's heading ("1 validation error
    for ModelConfig"), what it says after it."""
    lines = [PREFIX.sub("", ANSI.sub("", raw)).strip() for raw in log_text.splitlines()]
    lines = [text for text in lines if text and not NOISE.search(text)]
    for at in range(len(lines) - 1, -1, -1):
        line = lines[at]
        if re.search(r"\b\w*(Error|Exception)\b", line) and not line.startswith(
            ("File ", "Traceback")
        ):
            invalid = INVALID.search(line)
            why = invalid_reason(lines[at + 1 :]) if invalid else ""
            return (f"{invalid[1]}: {why}" if why else line)[:300]
    return lines[-1][:300] if lines else ""


#: The steps vLLM goes through while it starts, latest first: what its log
#: says in each and the share of the start (in %) each one spans.
STEPS = (
    (
        "api",
        re.compile(
            r"starting vllm api server|application startup|uvicorn running|available routes"
            r"|listening on http|server is listening|: model loaded",
            re.I,
        ),
        95,
        99,
    ),
    (
        "gpu",
        re.compile(
            r"capturing cuda graphs|graph capturing|kv cache (memory|size)|autotun|kernel warmup"
            r"|llama_context:|llama_kv_cache|warming up the model|threadpool init"
            r"|loaded multimodal model|n_slots =",
            re.I,
        ),
        72,
        95,
    ),
    (
        "compile",
        re.compile(
            r"torch\.compile|dynamo|compiling a graph|loading weights took|model loading took",
            re.I,
        ),
        60,
        72,
    ),
    (
        "weights",
        re.compile(
            r"checkpoint shards|checkpoint size|loading model from scratch|loading weights"
            r"|llama_model_loader|load_tensors|srv\s+load_model",
            re.I,
        ),
        8,
        60,
    ),
    ("download", re.compile(r"downloading|fetching \d+ files", re.I), 2, 8),
)
COUNTER = re.compile(r"\|\s*(\d+)/(\d+)\s*\[")


def startup_progress(log_text, elapsed, expected):
    """How far a model's server is in its start, 0 to 99, and the step it is
    in. The step bounds the guess; within it, vLLM's own counter when it
    shows one (shards, graphs), else the time gone against the time the
    start is expected to take."""
    lines = [
        PREFIX.sub("", ANSI.sub("", raw)).strip()
        for raw in re.split(r"[\r\n]+", log_text)
    ]
    step, low, high, share = "boot", 0, 8, None
    for line in reversed(lines):
        found = next((s for s in STEPS if s[1].search(line)), None)
        if found:
            step, _, low, high = found
            counter = COUNTER.search(line)
            if counter and int(counter.group(2)) > 1:
                share = int(counter.group(1)) / int(counter.group(2))
            break
    by_time = 100 * elapsed / expected if expected > 0 else 0
    done = max(low, min(high, by_time))
    if share is not None:
        done = max(done, low + (high - low) * share)
    return min(int(done), high, 99), step


def snapshot_gib(name, root=MODELS):
    """The size of a downloaded model's weights in GiB (0 when not there):
    the files of its quantisation, for a GGUF one."""
    repo, quant, revision = split_name(name)
    snap = snapshot_dir(repo, revision, root)
    if not snap:
        return 0.0
    if quant:
        found = {t.lower(): f for t, f in gguf_files(snap, repo).items()}
        files = found.get(quant.lower(), [])
    else:
        files = [f for f in files_in(snap) if f.endswith(WEIGHTS)]
    total = 0
    for f in files:
        try:
            total += os.stat(os.path.join(snap, f)).st_size
        except OSError:
            pass
    return total / 2**30


#: Requests a model server takes at once: a booking is one person (and the
#: agents they run). vLLM's 256 does not fit the cache of the hybrid models
#: (Qwen 3.5 and later refuse to start) and captures graphs for batches
#: nobody sends.
MAX_SEQS = 32

#: What a lab may not do to the machine: gain privileges (sudo and the other
#: setuid programs do nothing), hold capabilities, or fork without end.
LAB_LIMITS = [
    "--security-opt",
    "no-new-privileges",
    "--cap-drop",
    "ALL",
    "--pids-limit",
    "8192",
]

#: The labs' own network: no lab sees another (no icc), and what leaves it
#: goes through LAB_CHAIN, jumped to from DOCKER-USER.
LAB_NETWORK = "spark-labs"
LAB_SUBNET = "172.30.0.0/16"
LAB_BRIDGE = "br-sparklabs"
LAB_CHAIN = "SPARK-LABS"
#: Where a lab may not go: the lab's networks, the machines' public subnet,
#: link-local (cloud metadata) and carrier-grade NAT.
LAB_DENIED = [
    "10.0.0.0/8",
    "172.16.0.0/12",
    "192.168.0.0/16",
    "100.64.0.0/10",
    "169.254.0.0/16",
    "150.214.188.0/24",
]
#: The model servers of the machine (the portal gives them these ports).
MODEL_PORTS = "30000:44999"
#: Seconds between two looks at the network and its rules.
GUARD_CHECK = 60


def lab_rules(address):
    """What a lab may send, in order: answers to what came in, its machine's
    model servers, DNS and the web; nothing else (a miner on 443 still gets
    through, but no pool port, no SSH and nothing on the lab's networks)."""
    rules = [
        ["-m", "conntrack", "--ctstate", "RELATED,ESTABLISHED", "-j", "RETURN"],
        [
            "-p",
            "tcp",
            "-m",
            "conntrack",
            "--ctorigdst",
            address,
            "--ctorigdstport",
            MODEL_PORTS,
            "-j",
            "RETURN",
        ],
        ["-p", "udp", "--dport", "53", "-j", "RETURN"],
        ["-p", "tcp", "--dport", "53", "-j", "RETURN"],
    ]
    rules += [["-d", net, "-j", "REJECT"] for net in LAB_DENIED]
    rules += [
        ["-p", "tcp", "-m", "multiport", "--dports", "80,443", "-j", "RETURN"],
        ["-j", "REJECT"],
    ]
    return rules


def iptables(*args):
    try:
        res = subprocess.run(
            ["iptables", "-w", "10", *args],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        return res.returncode, res.stdout + res.stderr
    except (OSError, subprocess.TimeoutExpired) as e:
        return 1, str(e)


def guard_labs(address):
    """Make sure the labs' network and its rules are there (Docker or a
    reboot may have taken them). Returns what is wrong, or "" if nothing."""
    code, out = docker(
        "network",
        "inspect",
        "-f",
        '{{index .Options "com.docker.network.bridge.name"}}',
        LAB_NETWORK,
    )
    if code != 0:
        code, out = docker(
            "network",
            "create",
            "--driver",
            "bridge",
            "--subnet",
            LAB_SUBNET,
            "-o",
            f"com.docker.network.bridge.name={LAB_BRIDGE}",
            "-o",
            "com.docker.network.bridge.enable_icc=false",
            "--label",
            f"{LAB_NETWORK}=1",
            LAB_NETWORK,
        )
        if code != 0:
            return f"could not create the network {LAB_NETWORK}: {out.strip()[-200:]}"
    elif out.strip() != LAB_BRIDGE:
        return f"the network {LAB_NETWORK} is not on {LAB_BRIDGE}"
    rules = lab_rules(address)
    code, out = iptables("-S", LAB_CHAIN)
    if code != 0:
        code, out = iptables("-N", LAB_CHAIN)
        if code != 0:
            return f"could not create {LAB_CHAIN}: {out.strip()[-200:]}"
        out = ""
    have = [line for line in out.splitlines() if line.startswith(f"-A {LAB_CHAIN} ")]
    if len(have) != len(rules) or any(
        iptables("-C", LAB_CHAIN, *rule)[0] != 0 for rule in rules
    ):
        iptables("-F", LAB_CHAIN)
        for rule in rules:
            code, out = iptables("-A", LAB_CHAIN, *rule)
            if code != 0:
                return f"could not fill {LAB_CHAIN}: {out.strip()[-200:]}"
    jump = ["DOCKER-USER", "-i", LAB_BRIDGE, "-j", LAB_CHAIN]
    if iptables("-C", *jump)[0] != 0:
        code, out = iptables("-I", jump[0], "1", *jump[1:])
        if code != 0:
            return f"could not jump to {LAB_CHAIN}: {out.strip()[-200:]}"
    return ""


#: Mining software by name, and the pool protocol on a command line.
MINER = re.compile(
    r"\b(?:xmrig|xmr-stak|ethminer|lolminer|nbminer|gminer|nanominer|phoenixminer"
    r"|teamredminer|bzminer|srbminer\w*|cpuminer\w*|ccminer|t-rex)\b"
    r"|stratum\d?\+(?:tcp|ssl|tls)://",
    re.I,
)
#: Ports mining pools take work on (stratum): no lab has business there.
POOL_PORTS = {3333, 3334, 4444, 5555, 6666, 7777, 9999, 14433, 14444, 45700}
#: Seconds between two looks at what the labs run.
MINE_CHECK = 60
#: A GPU this busy (in %) this long (in seconds) with no code session on
#: the machine is none of the portal's doing: a miner renamed, or someone
#: working on the machine by hand. The admin is told who runs on it.
GPU_BUSY = 90
GPU_BUSY_FOR = 30 * 60
GPU_CHECK = 60

#: fastsafetensors lays each weights file whole on the GPU before placing
#: its tensors: a 46 GiB one (Gemma 4 31B) runs the machine out of memory.
BIG_SHARD_GIB = 16


def largest_shard_gib(name, root=MODELS):
    """The size in GiB of a downloaded model's biggest .safetensors file;
    None when it is not downloaded."""
    repo, _quant, revision = split_name(name)
    snap = snapshot_dir(repo, revision, root)
    if not snap:
        return None
    sizes = [0]
    for f in files_in(snap):
        if f.endswith(".safetensors"):
            try:
                sizes.append(os.stat(os.path.join(snap, f)).st_size)
            except OSError:
                pass
    return max(sizes) / 2**30


#: Models with bigger files are rewritten once, in pieces of PIECE_GIB, under
#: MODELS/RESHARDED/<org--model>/<commit>: fastsafetensors reads those.
PIECE_GIB = 4
RESHARDED = "resharded"
CHUNK = 64 * 2**20
FORGET_EVERY = 2**30


def resharded_dir(name, root=MODELS):
    """The folder with a model's weights rewritten in pieces (see reshard)
    for the commit downloaded; None when there is none (yet)."""
    repo, _quant, revision = split_name(name)
    snap = snapshot_dir(repo, revision, root)
    if not snap:
        return None
    out = os.path.join(root, RESHARDED, repo.replace("/", "--"), os.path.basename(snap))
    index = os.path.join(out, "model.safetensors.index.json")
    return out if os.path.isfile(index) else None


def safetensors_header(path):
    """(the header of a .safetensors file, where its data starts)."""
    with open(path, "rb") as fh:
        size = int.from_bytes(fh.read(8), "little")
        return json.loads(fh.read(size)), 8 + size


def _forget(fh):
    """Drop a file's pages from the page cache: on the GB10 it is the GPU's
    memory too, and a model starting meanwhile would count it as taken."""
    try:
        fh.flush()
        os.fdatasync(fh.fileno())
        os.posix_fadvise(fh.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    except (OSError, AttributeError, ValueError):
        pass


def weights_files(snap):
    """The .safetensors files of a snapshot that hold the model: those its
    index names, every one when it has no index that names them."""
    every = [f for f in files_in(snap) if f.endswith(".safetensors")]
    named = indexed_files(snap)
    return [f for f in every if f in named] or every


def reshard(snap, out, piece=PIECE_GIB * 2**30):
    """Write the weights of the snapshot ``snap`` again in files of at most
    ``piece`` bytes (a tensor bigger than that alone in its file), with
    their index and a copy of everything else, into ``out``: built in
    ``out``.partial and renamed when complete. The bytes go across as they
    are; no torch needed. When the model's index names its weights files,
    only those are rewritten: other .safetensors files (Inkling 2's
    mtp.safetensors, Mistral's consolidated.safetensors) are not the
    model's and are copied as they are."""
    tmp = out + ".partial"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    weights = weights_files(snap)
    tensors, meta = [], {}
    for f in weights:
        head, start = safetensors_header(os.path.join(snap, f))
        meta.update(head.pop("__metadata__", None) or {})
        for tname, info in sorted(
            head.items(), key=lambda kv: kv[1]["data_offsets"][0]
        ):
            tensors.append((f, start, tname, info))
    pieces, size = [[]], 0
    for t in tensors:
        n = t[3]["data_offsets"][1] - t[3]["data_offsets"][0]
        if pieces[-1] and size + n > piece:
            pieces.append([])
            size = 0
        pieces[-1].append(t)
        size += n
    weight_map, total = {}, 0
    for i, part in enumerate(pieces, 1):
        fname = f"model-{i:05d}-of-{len(pieces):05d}.safetensors"
        head, offset = {}, 0
        for _f, _start, tname, info in part:
            n = info["data_offsets"][1] - info["data_offsets"][0]
            head[tname] = {
                "dtype": info["dtype"],
                "shape": info["shape"],
                "data_offsets": [offset, offset + n],
            }
            offset += n
            weight_map[tname] = fname
        total += offset
        if meta:
            head["__metadata__"] = meta
        raw = json.dumps(head, separators=(",", ":")).encode()
        raw += b" " * (-len(raw) % 8)
        with open(os.path.join(tmp, fname), "wb") as w:
            w.write(len(raw).to_bytes(8, "little") + raw)
            pending = 0
            for f, start, _tname, info in part:
                a, b = info["data_offsets"]
                with open(os.path.join(snap, f), "rb") as r:
                    r.seek(start + a)
                    left = b - a
                    while left:
                        buf = r.read(min(CHUNK, left))
                        if not buf:
                            raise OSError(f"{f} ends early")
                        w.write(buf)
                        left -= len(buf)
                        pending += len(buf)
                        if pending >= FORGET_EVERY:
                            _forget(r)
                            _forget(w)
                            pending = 0
                    _forget(r)
            _forget(w)
    for f in files_in(snap):
        if f in weights or f == "model.safetensors.index.json":
            continue
        os.makedirs(os.path.dirname(os.path.join(tmp, f)), exist_ok=True)
        shutil.copyfile(os.path.join(snap, f), os.path.join(tmp, f))
    with open(os.path.join(tmp, "model.safetensors.index.json"), "w") as fh:
        json.dump({"metadata": {"total_size": total}, "weight_map": weight_map}, fh)
    shutil.rmtree(out, ignore_errors=True)
    os.replace(tmp, out)
    return out


def to_reshard(root=MODELS):
    """The downloaded models (not GGUF) with a weights file over
    BIG_SHARD_GIB and no copy in pieces yet."""
    return [
        name
        for name in cached_models(root)
        if ":" not in name
        and (largest_shard_gib(name, root) or 0) > BIG_SHARD_GIB
        and not resharded_dir(name, root)
    ]


def stale_reshards(root=MODELS):
    """Copies in pieces nobody can use: their snapshot is gone from the
    cache, or they were left half done."""
    out = []
    top = os.path.join(root, RESHARDED)
    try:
        repos = sorted(os.listdir(top))
    except OSError:
        return out
    for repo in repos:
        try:
            commits = sorted(os.listdir(os.path.join(top, repo)))
        except OSError:
            continue
        snaps = os.path.join(root, "hub", "models--" + repo, "snapshots")
        for commit in commits:
            if commit.endswith(".partial") or not os.path.isdir(
                os.path.join(snaps, commit)
            ):
                out.append(os.path.join(top, repo, commit))
    return out


def inside(path, root=MODELS):
    """Where ``path``, under the models' folder, is seen from a model server."""
    return "/root/.cache/huggingface/" + os.path.relpath(path, root)


def _vllm_server(session, max_len, runtime, facts, rules, root, fast):
    """vLLM, on the branch booked when there is one. On the GB10's shared
    memory vLLM's usual loader copies the weights at about 140 MB/s (a
    minute and a half for 14 GiB): they are read with fastsafetensors (a
    couple of seconds) when the files are of a sensible size, or rewritten
    in pieces of one, and ``fast`` is on; else read ahead into the page
    cache first. What vLLM compiles for the GB10 is kept on the machine, a
    folder per runtime (each builds with its own versions of everything)."""
    name = session["model"]
    repo, _quant, revision = split_name(name)
    shard = largest_shard_gib(name, root)
    pieces = (
        resharded_dir(name, root) if fast and (shard or 0) > BIG_SHARD_GIB else None
    )
    args = [
        "vllm",
        "serve",
        inside(pieces, root) if pieces else repo,
        "--served-model-name",
        name,
        "--gpu-memory-utilization",
        str(session["gpu_share"]),
        "--max-model-len",
        str(max_len),
        "--max-num-seqs",
        str(MAX_SEQS),
    ]
    if revision and not pieces:
        args += ["--revision", revision, "--tokenizer-revision", revision]
    if fast and (pieces or (shard is not None and shard <= BIG_SHARD_GIB)):
        args += ["--load-format", "fastsafetensors"]
    else:
        args += ["--safetensors-load-strategy", "prefetch"]
    args += modelspec.extra_args(rules, runtime, facts)
    cache = runtime.get("compile_cache") or "compile-cache"
    mounts = ["-v", f"{root}:/root/.cache/huggingface"]
    for folder_name, path in COMPILE_CACHES:
        mounts += ["-v", f"{root}/{cache}/{folder_name}:{path}"]
    # Installed already: no asking the Hub about every file (and no
    # waiting on it when it is slow or down).
    return {
        "args": args,
        "mounts": mounts,
        "key": "VLLM_API_KEY",
        "env": {"HF_HUB_OFFLINE": "1"},
    }


def _llama_server(session, max_len, runtime, facts, rules, root, fast):
    """llama.cpp's llama-server (the image's entrypoint), on the files of
    the quantisation as installed, and its projector when the repo has one
    (images): every layer on the GPU, the model's own template (--jinja) so
    that thinking comes back as reasoning_content, as vLLM's does. The
    image's CUDA compiles its kernels for the GB10 on the first request
    (half a minute): kept on the shared disk, the next servers find them
    done."""
    name = session["model"]
    repo, _quant, _revision = split_name(name)
    snap = snapshot_dir(repo, "", root) or ""
    args = [
        "-m",
        f"{inside(snap, root)}/{facts['main']}",
        "--alias",
        name,
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
        "--jinja",
        "-ngl",
        "999",
        "-c",
        str(max_len),
    ]
    if facts.get("mmproj") and os.path.exists(os.path.join(snap, facts["mmproj"])):
        args += ["--mmproj", f"{inside(snap, root)}/{facts['mmproj']}"]
    args += modelspec.extra_args(rules, runtime, facts)
    return {
        "args": args,
        "mounts": ["-v", f"{root}:/root/.cache/huggingface"],
        "key": "LLAMA_API_KEY",
        "env": {
            "HF_HOME": "/root/.cache/huggingface",
            "CUDA_CACHE_PATH": "/root/.cache/huggingface/cuda-cache",
            "CUDA_CACHE_MAXSIZE": "4294967296",
        },
    }


#: How a runtime of each family is started: one way per family, the same
#: for every model it serves (what a model needs more comes from the rules).
SERVERS = {"vllm": _vllm_server, "llama": _llama_server}


def model_command(session, max_len, runtime, facts, rules=(), root=MODELS, fast=True):
    """How to start a session's model server on ``runtime``, for the model
    of ``facts`` (read from its installed files): {"runtime", "image",
    "entry" (docker's options for the entrypoint), "args" (after the image),
    "mounts", "key" (the variable its API key goes in), "env"}."""
    spec = SERVERS[runtime["family"]](
        session, max_len, runtime, facts, list(rules), root, fast
    )
    entry = []
    if runtime.get("entrypoint"):
        # The image begins with its own program (vLLM's, ``vllm serve``):
        # the agent's command takes its place.
        entry = ["--entrypoint", spec["args"][0]]
        spec["args"] = spec["args"][1:]
    return {
        **spec,
        "runtime": runtime["name"],
        "image": runtime["image"],
        "entry": entry,
    }


# -- installing models ---------------------------------------------------------

#: Room the models' disk keeps free after an install, at least (GiB).
INSTALL_SPARE_GIB = 100
#: Seconds an install may go without a byte more before it is given up.
INSTALL_STALL = 15 * 60
#: Seconds before installing again what failed: after the first failure,
#: the second, and from then on.
INSTALL_RETRY = (600, 1800, 3600)
#: Where the agent serves its installed models to the other machines.
PEER_PORT = 18765
COPY_CHUNK = 16 * 2**20
BLOB = re.compile(r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$")
COMMIT = re.compile(r"^[0-9a-f]{40}$")
REF = re.compile(r"^[\w.-]{1,100}$")
#: What the agent runs in a vLLM image (it has huggingface_hub) to download
#: a model's files from the Hub into the cache: exactly those the facts
#: list, at the branch booked.
HUB_DOWNLOAD = """
import json, sys
from huggingface_hub import snapshot_download
a = json.loads(sys.argv[1])
print(snapshot_download(repo_id=a["repo"], revision=a["revision"],
                        allow_patterns=a["files"], max_workers=8))
"""


def installed(name, root=MODELS, here=None):
    """Whether model ``name`` is all on this machine's disk, as
    cached_models lists them (``here``, when already listed)."""
    here = cached_models(root) if here is None else here
    return name.lower() in {n.lower() for n in here}


def local_facts(name, root=MODELS):
    """The facts of a model on this machine's disk, from its files; None
    when it is not here or they cannot be read."""
    repo, _quant, revision = split_name(name)
    snap = snapshot_dir(repo, revision, root)
    if not snap:
        return None
    try:
        return modelspec.facts_on_disk(name, snap)
    except (OSError, ValueError, LookupError):
        return None


def glob_escape(path):
    """A file's path as an fnmatch pattern that matches it alone."""
    return re.sub(r"([*?\[])", r"[\1]", path)


def blob_bytes(repo, root=MODELS):
    """Bytes in a repo's blobs folder, the files being written included (an
    entry that links into a store the repos share counts what it links to)."""
    total = 0
    try:
        with os.scandir(os.path.join(repo_dir(repo, root), "blobs")) as entries:
            for entry in entries:
                try:
                    total += entry.stat().st_size
                except OSError:
                    pass
    except OSError:
        pass
    return total


def safe_rel(rel):
    """Whether ``rel`` is a plain relative path (no way out of its folder)."""
    parts = rel.replace("\\", "/").split("/")
    return (
        bool(rel)
        and not rel.startswith("/")
        and all(p not in ("", ".", "..") for p in parts)
    )


def blob_name(path, base):
    """The name a snapshot file has in its repo's blobs/ (``base``/blobs),
    which the Hub gives by content: the sha256 of a big (LFS) file, git's
    sha1 of a small one; "" when it has none. Newer huggingface_hub keeps
    that entry as a link too, into a store every repo shares whose names are
    another hash (Xet's), so the name is that of the hop into blobs/, not
    that of the file the links end at."""
    blobs = os.path.realpath(os.path.join(base, "blobs"))
    for _ in range(8):
        if not os.path.islink(path):
            return ""
        path = os.path.join(os.path.dirname(path), os.readlink(path))
        if os.path.realpath(os.path.dirname(path)) == blobs:
            return os.path.basename(path)
    return ""


def peer_manifest(name, root=MODELS, here=None):
    """What another machine needs to copy model ``name`` from this one:
    {"name", "repo", "revision", "commit", "files": [{"path", "blob",
    "size"}]}; None unless it is all here."""
    if not installed(name, root, here):
        return None
    repo, _quant, revision = split_name(name)
    snap = snapshot_dir(repo, revision, root)
    facts = local_facts(name, root)
    if not snap or facts is None:
        return None
    files = []
    for rel in sorted(facts["files"]):
        path = os.path.join(snap, rel)
        if not os.path.isfile(path):
            return None
        blob = blob_name(path, repo_dir(repo, root))
        files.append(
            {
                "path": rel,
                "blob": blob if BLOB.match(blob) else "",
                "size": os.path.getsize(path),
            }
        )
    return {
        "name": name,
        "repo": repo,
        "revision": revision or "main",
        "commit": os.path.basename(snap),
        "files": files,
    }


def _digest(blob, size):
    """What checks a file as it arrives, by its name in blobs/: the sha256
    of a big (LFS) file, git's sha1 of a small one; None without a name."""
    if len(blob) == 64:
        return hashlib.sha256()
    if len(blob) == 40:
        digest = hashlib.sha1()
        digest.update(b"blob %d\0" % size)
        return digest
    return None


def receive(response, target, size, blob="", progress=None):
    """Write what ``response`` sends to ``target``: aside first, checked
    (its size, and its hash when its name is one), then renamed whole."""
    tmp = target + ".incomplete"
    digest = _digest(blob, size)
    got = 0
    try:
        with response, open(tmp, "wb") as out:
            while True:
                chunk = response.read(COPY_CHUNK)
                if not chunk:
                    break
                out.write(chunk)
                got += len(chunk)
                if digest is not None:
                    digest.update(chunk)
                if progress is not None:
                    progress(len(chunk))
        if got != size:
            raise OSError(f"{os.path.basename(target)}: {got} bytes of {size}")
        if digest is not None and digest.hexdigest() != blob:
            raise OSError(f"{os.path.basename(target)} arrived damaged")
        os.replace(tmp, target)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def copy_from_peer(manifest, fetch, root=MODELS, progress=None):
    """Copy a model another machine has into this machine's cache, in the
    Hugging Face layout the servers read: each file into blobs/ under its
    name there (checked as it arrives), the snapshot's links to them and,
    last, the ref. ``fetch(path)`` opens the peer's file. A file already
    here whole is not copied again. Raises OSError when one fails."""
    repo, commit = manifest.get("repo", ""), manifest.get("commit", "")
    revision = manifest.get("revision") or "main"
    if split_name(repo)[0] != repo or not NAME.match(repo):
        raise OSError(f"not a model: {repo!r}")
    if not COMMIT.match(commit) or not REF.match(revision):
        raise OSError("the other machine named its copy strangely")
    base = repo_dir(repo, root)
    blobs = os.path.join(base, "blobs")
    snap = os.path.join(base, "snapshots", commit)
    os.makedirs(blobs, exist_ok=True)
    os.makedirs(snap, exist_ok=True)
    for item in manifest.get("files") or []:
        rel, size, blob = item["path"], int(item["size"]), item.get("blob") or ""
        if not safe_rel(rel) or (blob and not BLOB.match(blob)):
            raise OSError(f"not a file to copy: {rel!r}")
        link = os.path.join(snap, rel)
        target = os.path.join(blobs, blob) if blob else link
        if not (os.path.isfile(target) and os.path.getsize(target) == size):
            os.makedirs(os.path.dirname(target), exist_ok=True)
            receive(fetch(rel), target, size, blob, progress)
        elif progress is not None:
            progress(size)
        if blob:
            os.makedirs(os.path.dirname(link), exist_ok=True)
            if os.path.lexists(link):
                if os.path.realpath(link) == os.path.realpath(target):
                    continue
                os.unlink(link)
            os.symlink(os.path.relpath(target, os.path.dirname(link)), link)
    os.makedirs(os.path.join(base, "refs"), exist_ok=True)
    tmp = os.path.join(base, "refs", f".{revision}.new")
    with open(tmp, "w") as fh:
        fh.write(commit)
    os.replace(tmp, os.path.join(base, "refs", revision))


def install_report(state, now=None):
    """What a session waiting for its model is told while it installs: the
    share done, the seconds left (at the speed so far) and a line."""
    now = time.monotonic() if now is None else now
    done, total = int(state.get("done") or 0), int(state.get("total") or 0)
    out = {"detail": "installing the model"}
    if total > 0:
        out["progress"] = min(int(99 * done / total), 99)
        out["detail"] = (
            f"installing the model from {state.get('source') or 'the Hub'}: "
            f"{done / GIB:.1f} of {total / GIB:.1f} GiB"
        )
        elapsed = now - float(state.get("began") or now)
        if done > 0 and elapsed > 5:
            out["eta"] = int((total - done) / (done / elapsed))
    return out


# -- what a runtime can serve ----------------------------------------------------


def probe_vllm(image):
    """What a vLLM image serves, asked to the image itself."""
    code, out = docker(
        "run",
        "--rm",
        "--entrypoint",
        "python3",
        image,
        "-c",
        modelspec.VLLM_PROBE,
        timeout=900,
    )
    lines = [line for line in out.splitlines() if line.startswith("{")]
    if code != 0 or not lines:
        raise OSError(last_words(out) or f"docker run exited {code}")
    return json.loads(lines[-1])


def probe_llama(image):
    """What a llama.cpp image serves, from the sources of the commit its
    labels say it was built from."""
    code, out = docker("image", "inspect", "--format", "{{json .Config.Labels}}", image)
    try:
        labels = json.loads(out) if code == 0 else {}
    except ValueError:
        labels = {}
    revision = str((labels or {}).get("org.opencontainers.image.revision") or "")
    if not re.fullmatch(r"[0-9a-f]{7,40}", revision):
        raise OSError("the image does not say which llama.cpp commit it is")

    def source(file):
        url = modelspec.LLAMA_SOURCES.format(rev=revision, file=file)
        with urllib.request.urlopen(url, timeout=30) as res:
            return res.read().decode("utf-8", "replace")

    caps = modelspec.llama_capabilities(
        source("llama-arch.cpp"), source("llama-vocab.cpp")
    )
    caps["version"] = str(
        labels.get("org.opencontainers.image.version") or revision[:10]
    )
    return caps


#: How the capabilities of an image of each family are read.
PROBES = {"vllm": probe_vllm, "llama": probe_llama}
#: Seconds after which the portal hears a runtime's capabilities again.
CAPS_AGAIN = 1800


#: A traceback through fastsafetensors' loader (not its warnings).
FAST_LOAD_FAILED = re.compile(
    r'File "[^"]*fastsafetensors|fastsafetensors_weights_iterator', re.I
)


def mining_processes(top_text):
    """(pid, command) of the miners in ``docker top <lab> -eo pid,args``."""
    found = []
    for line in top_text.splitlines()[1:]:
        pid, _, command = line.strip().partition(" ")
        if pid.isdigit() and MINER.search(command):
            found.append((int(pid), command.strip()))
    return found


def _address(hexaddr):
    raw = bytes.fromhex(hexaddr)
    raw = b"".join(raw[i : i + 4][::-1] for i in range(0, len(raw), 4))
    return socket.inet_ntop(socket.AF_INET if len(raw) == 4 else socket.AF_INET6, raw)


def pool_connections(net_text):
    """(remote address, socket inode) of the open TCP connections to a pool
    port, from a ``/proc/<pid>/net/tcp`` or ``tcp6`` table."""
    found = []
    for line in net_text.splitlines()[1:]:
        f = line.split()
        if len(f) < 10 or f[3] != "01":  # 01: established
            continue
        host, _, port = f[2].rpartition(":")
        if int(port, 16) in POOL_PORTS:
            found.append((f"{_address(host)}:{int(port, 16)}", f[9]))
    return found


def socket_owners(pids, inodes):
    """The pids among ``pids`` that hold one of the sockets ``inodes``."""
    wanted = {f"socket:[{i}]" for i in inodes}
    owners = set()
    for pid in pids:
        try:
            fds = os.listdir(f"/proc/{pid}/fd")
        except OSError:
            continue
        for fd in fds:
            try:
                if os.readlink(f"/proc/{pid}/fd/{fd}") in wanted:
                    owners.add(pid)
                    break
            except OSError:
                continue
    return owners


def nvidia_smi(*query):
    """What nvidia-smi answers to ``query``, as CSV; empty if it cannot."""
    try:
        res = subprocess.run(
            ["nvidia-smi", *query, "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return res.stdout if res.returncode == 0 else ""


def gpu_use(text):
    """The busiest GPU's use in %, from nvidia-smi; None if it says none."""
    values = [int(v) for v in re.findall(r"^\s*(\d+)\s*$", text, re.M)]
    return max(values) if values else None


def gpu_processes(text):
    """The pids computing on the GPU, from nvidia-smi."""
    pids = []
    for line in text.splitlines():
        pid = line.split(",")[0].strip()
        if pid.isdigit():
            pids.append(int(pid))
    return pids


def gpu_memory(text):
    """What each process holds on the GPU, in MiB, from nvidia-smi
    (``pid, used_memory``); one it gives no figure for is left out."""
    held = {}
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
            held[int(parts[0])] = int(parts[1])
    return held


def container_of(pid):
    """The full id of the container a process runs in; "" if none."""
    try:
        with open(f"/proc/{pid}/cgroup") as fh:
            found = re.search(r"docker[-/]([0-9a-f]{64})", fh.read())
    except OSError:
        return ""
    return found.group(1) if found else ""


def lab_memory_gb(session):
    """The memory of a session's lab, in GiB: what was booked when it is
    for code, 16 beside a model."""
    if session.get("mode") == "code":
        return max(int(session.get("memory_gb") or 0), 4)
    return 16


def memory_used(current, stat_text, key="inactive_file"):
    """Bytes in use as docker stats counts them: the cgroup's memory less
    the file cache nobody has touched lately, which the kernel takes back
    first."""
    for line in stat_text.splitlines():
        name, _, value = line.partition(" ")
        if name == key and value.strip().isdigit():
            return max(current - int(value), 0)
    return current


def cgroup_memory_used(cid, root=CGROUP):
    """Bytes a container uses (memory_used); None if its cgroup is not
    where docker puts it with systemd, with cgroupfs or with cgroup v1."""
    for folder, current, key in (
        (f"{root}/system.slice/docker-{cid}.scope", "memory.current", "inactive_file"),
        (f"{root}/docker/{cid}", "memory.current", "inactive_file"),
        (f"{root}/memory/docker/{cid}", "memory.usage_in_bytes", "total_inactive_file"),
    ):
        try:
            with open(os.path.join(folder, current)) as fh:
                used = int(fh.read())
            with open(os.path.join(folder, "memory.stat")) as fh:
                stat = fh.read()
        except (OSError, ValueError):
            continue
        return memory_used(used, stat, key)
    return None


def who_runs(pid, containers=None):
    """Whose a process is: its user, its container (by name, from
    ``containers``, short id to name) and its command line."""
    root = f"/proc/{pid}"
    user = "?"
    try:
        with open(f"{root}/status") as fh:
            for line in fh:
                if line.startswith("Uid:"):
                    uid = int(line.split()[1])
                    try:
                        user = pwd.getpwuid(uid).pw_name
                    except KeyError:
                        user = str(uid)
                    break
    except (OSError, ValueError, IndexError):
        pass
    where = ""
    try:
        with open(f"{root}/cgroup") as fh:
            found = re.search(r"docker[-/]([0-9a-f]{12,64})", fh.read())
        if found:
            short = found.group(1)[:12]
            where = (containers or {}).get(short, short)
    except OSError:
        pass
    try:
        with open(f"{root}/cmdline", "rb") as fh:
            command = fh.read().replace(b"\0", b" ").decode(errors="replace")
    except OSError:
        command = ""
    line = f"{pid} {user}" + (f" [{where}]" if where else "")
    return user, f"{line}: {command.strip()[:200]}"


def fast_load_failed(log_text):
    """Whether a model server died in fastsafetensors' loader: some
    checkpoints it cannot read, and those start again the usual way."""
    return bool(FAST_LOAD_FAILED.search(log_text))


#: The guess of a first start: compiling for the GB10 and the rest, plus
#: the weights.
GUESS_BASE = 90
GUESS_PER_GIB = 1.5


def _fingerprint(value):
    return hashlib.sha1(json.dumps(value, sort_keys=True).encode()).hexdigest()


def keep(path, data):
    """Write ``data`` as JSON to ``path`` in one go (logged if it cannot)."""
    try:
        tmp = path + ".new"
        with open(tmp, "w") as fh:
            json.dump(data, fh)
        os.replace(tmp, path)
    except OSError as e:
        log(f"spark-sessions: could not keep {path} ({e})")


def expected_start(name, learned, root=MODELS, told=None):
    """Seconds a model's start should take: as long as it took last time
    here, else what the portal expects (it knows the size of models not yet
    downloaded and how long downloads take), else a guess from the size of
    its weights (GUESS_PER_GIB s per GiB plus GUESS_BASE for the rest)."""
    if learned.get(name):
        return float(learned[name])
    if isinstance(told, (int, float)) and not isinstance(told, bool) and told > 0:
        return float(told)
    return GUESS_BASE + GUESS_PER_GIB * snapshot_gib(name, root)


def parse_started(text):
    """Docker's StartedAt (nanoseconds, Z) as an aware datetime, or None."""
    m = re.match(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)", text.strip())
    if not m or m.group(1).startswith("0001"):
        return None
    return datetime.strptime(m.group(1), "%Y-%m-%dT%H:%M:%S").replace(
        tzinfo=timezone.utc
    )


def is_embedding(name, root=MODELS):
    """Whether a downloaded model is an embedding one (brings modules.json)."""
    repo, quant, revision = split_name(name)
    snap = snapshot_dir(repo, revision, root)
    return bool(snap) and not quant and "modules.json" in files_in(snap)


def local_models(root=MODELS):
    """[(name, GiB, kind)] of the downloaded models, for a code session:
    kind is "GGUF", "embedding" or "" (one transformers can load)."""
    out = []
    for name in cached_models(root):
        if split_name(name)[1]:
            kind = "GGUF"
        else:
            kind = "embedding" if is_embedding(name, root) else ""
        out.append((name, round(snapshot_gib(name, root), 1), kind))
    return out


def example_model(models, memory_gb):
    """The model the welcome notebook loads as an example: the smallest one
    transformers can load as a chat model that fits the booking."""
    fits = [
        (gib, name)
        for name, gib, kind in models
        if not kind and "@" not in name and 0 < gib <= max(memory_gb, 4) * 0.8
    ]
    return min(fits)[1] if fits else None


def welcome_notebook(session, models=(), shared=()):
    """A first notebook for the home: where things are and how to call the
    model, or (a code session) which models are here and how to load one."""
    groups = ""
    if shared:
        names = ", ".join(f"`groups/{n}`" for n in shared)
        groups = (
            f"- **{names}**: your groups' data, read only. Read it from there"
            " and save what you make in `storage/`.\n"
        )
    cells = [
        "# Your Spark session\n\n"
        "- **`storage/`** is your own folder: what you save there stays.\n"
        + groups
        + "- **`models-readonly/`** holds the models already downloaded on the"
        " machine: load them from there, but save your work elsewhere.\n"
        "- When the booking ends, everything else (this notebook too) is kept in"
        " `storage/past-sessions/`, and «Continue» on the Sessions page picks"
        " it up again.",
    ]
    code = []
    if session.get("model"):
        cells.append(
            f"## The model: `{session['model']}`\n\n"
            "`OPENAI_BASE_URL`, `OPENAI_API_KEY` and `MODEL` are already set."
        )
        code.append(
            "import os\nfrom openai import OpenAI\n\n"
            "client = OpenAI()\n"
            "reply = client.chat.completions.create(\n"
            "    model=os.environ['MODEL'],\n"
            "    messages=[{'role': 'user', 'content': 'Hi, who are you?'}],\n"
            ")\nprint(reply.choices[0].message.content)"
        )
    else:
        memory = int(session.get("memory_gb") or 0)
        rows = "".join(
            f"| `{name}` | {gib:g} | {kind} |\n"
            for name, gib, kind in sorted(models, key=lambda m: m[0].lower())
        )
        text = f"## The GPU\n\nAll of it, with **{memory} GB** of memory booked."
        if rows:
            text += (
                "\n\n## Models on this machine\n\n"
                "In `models-readonly/`, ready to load without downloading"
                " (GGUF ones are for llama.cpp).\n\n"
                "| Model | GiB | |\n|---|---:|---|\n" + rows
            )
        text += (
            "\n\nAny other model downloads into `~/.cache`, which is not kept"
            " when the booking ends."
        )
        cells.append(text)
        code.append(
            "import torch\nprint(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
        )
        example = example_model(models, memory)
        if example:
            repo, _quant, revision = split_name(example)
            code.append("%pip install -q transformers accelerate")
            code.append(
                "import os\n"
                "from huggingface_hub import snapshot_download\n"
                "from transformers import AutoModelForCausalLM, AutoTokenizer\n\n"
                f"name = {repo!r}\n"
                "path = snapshot_download(\n"
                "    name,\n"
                "    cache_dir=os.path.expanduser('~/models-readonly'),\n"
                "    local_files_only=True,\n"
                ")\n"
                "tokenizer = AutoTokenizer.from_pretrained(path)\n"
                "model = AutoModelForCausalLM.from_pretrained(\n"
                "    path, dtype='auto', device_map='cuda'\n"
                ")\n\n"
                "messages = [{'role': 'user', 'content': 'Hi, who are you?'}]\n"
                "inputs = tokenizer.apply_chat_template(\n"
                "    messages, add_generation_prompt=True, return_tensors='pt',"
                " return_dict=True\n"
                ").to('cuda')\n"
                "output = model.generate(**inputs, max_new_tokens=100)\n"
                "print(tokenizer.decode(output[0][inputs['input_ids'].shape[1]:],"
                " skip_special_tokens=True))"
            )
    nb_cells = [{"cell_type": "markdown", "metadata": {}, "source": c} for c in cells]
    nb_cells += [
        {
            "cell_type": "code",
            "metadata": {},
            "execution_count": None,
            "outputs": [],
            "source": c,
        }
        for c in code
    ]
    return {
        "cells": nb_cells,
        "metadata": {
            "kernelspec": {
                "name": "python3",
                "display_name": "Python 3",
                "language": "python",
            }
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def identity_files(user, uid):
    """/etc/passwd and /etc/group for the console: the image does not know
    the person's uid, and a shell without a name for it says so at every prompt."""
    passwd = (
        "root:x:0:0:root:/root:/bin/bash\n"
        "nobody:x:65534:65534:nobody:/nonexistent:/usr/sbin/nologin\n"
        f"{user}:x:{uid}:{uid}:{user}:/home/{user}:/bin/bash\n"
    )
    group = f"root:x:0:\nnogroup:x:65534:\n{user}:x:{uid}:\n"
    return passwd, group


#: JupyterLab settings of every console: no news nor update checks (a
#: pop-up about Jupyter's news is not what the person came for).
LAB_SETTINGS = {
    "@jupyterlab/apputils-extension/notification.jupyterlab-settings": {
        "checkForUpdates": False,
        "fetchNews": "false",
    },
}


def load_helpers(folder, owner=0):
    """The helpers installed in ``folder``, by name: the modules there that
    give HELPER_PARTS, in files and a folder ``owner`` owns and nobody else
    may write. A module that is not so, or that fails to load, is left out
    (and said in the log)."""
    found = {}
    try:
        st = os.stat(folder)
        names = sorted(os.listdir(folder))
    except OSError:
        return found
    if st.st_uid != owner or st.st_mode & 0o022:
        log(f"spark-sessions: helpers in {folder} left out: others may write there")
        return found
    for file_name in names:
        name, ext = os.path.splitext(file_name)
        if ext != ".py" or not HELPER_NAME.match(name):
            continue
        path = os.path.join(folder, file_name)
        try:
            st = os.stat(path)
            if st.st_uid != owner or st.st_mode & 0o022:
                log(f"spark-sessions: helper {name} left out: others may write it")
                continue
            spec = importlib.util.spec_from_file_location(f"spark_helper_{name}", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        except Exception as e:
            log(f"spark-sessions: helper {name} left out: {type(e).__name__}: {e}")
            continue
        missing = [part for part in HELPER_PARTS if not hasattr(module, part)]
        if missing:
            log(f"spark-sessions: helper {name} left out: no {', '.join(missing)}")
            continue
        found[name] = module
    return found


def helper_state(module, said, running):
    """(state, detail) that a helper's module reads in what it said, as
    short printable text."""
    state, detail = module.state(said, running)

    def text(value, most):
        return "".join(ch for ch in str(value or "") if ch.isprintable())[:most]

    return text(state, 20), text(detail, 300)


def past_folder(user, sid):
    """Where the home of session ``sid`` is kept, in the owner's storage."""
    return os.path.join(STORAGE, user, PAST, f"session-{int(sid)}")


def is_environment(path):
    """Whether the folder ``path`` is a Python environment (a venv or a
    conda one): thousands of files that can be installed again."""
    return os.path.isfile(os.path.join(path, "pyvenv.cfg")) or os.path.isdir(
        os.path.join(path, "conda-meta")
    )


def home_entries(src, below=".", environments=True):
    """What may be kept of the home ``src`` (of its folder ``below``), in
    order, as (kind, path, relative path): "dir", "link" and "file". Leaves
    out caches, the session's own links and the trash. With
    ``environments``, a Python environment is one "env" entry, not gone into."""
    for here, dirs, files in os.walk(os.path.join(src, below)):
        rel_dir = os.path.normpath(os.path.relpath(here, src))
        top = rel_dir == "."
        keep = []
        for d in sorted(dirs):
            path = os.path.join(here, d)
            rel = os.path.normpath(os.path.join(rel_dir, d))
            if d in NOT_SAVED or (top and d in NOT_SAVED_TOP) or rel in NOT_SAVED_PATHS:
                continue
            if os.path.islink(path):
                files.append(d)
                continue
            if environments and is_environment(path):
                yield "env", path, rel
                continue
            keep.append(d)
            yield "dir", path, rel
        dirs[:] = keep
        for f in sorted(files):
            if top and f in NOT_SAVED_TOP:
                continue
            path = os.path.join(here, f)
            rel = os.path.normpath(os.path.join(rel_dir, f))
            if os.path.islink(path):
                yield "link", path, rel
            elif os.path.isfile(path):
                yield "file", path, rel


def _size(path):
    try:
        return os.lstat(path).st_size
    except OSError:
        return 0


def pack_home(src, dst, max_bytes, max_file):
    """Keep the home ``src`` as one archive, ``dst``/home.tar (run as the
    owner). Skips caches, the session's own links and the trash, files over
    ``max_file`` and whatever would go past ``max_bytes``, and a file that
    cannot be opened. Python environments go in last, each whole or not at
    all (half an environment does not work): the work comes first. The
    archive is written as home.tar.part and takes its name only once it is
    whole; anything else that goes wrong stops it (and the try is made
    again). Returns (bytes kept, [relative paths skipped])."""
    kept, skipped, environments = 0, [], []
    os.makedirs(dst, exist_ok=True)
    final = os.path.join(dst, ARCHIVE)
    part = final + ".part"

    def add(tar, kind, path, rel):
        nonlocal kept
        if kind != "file":
            tar.add(path, rel, recursive=False)
            return
        try:
            fh = open(path, "rb")
        except OSError:
            skipped.append(rel)
            return
        with fh:
            info = tar.gettarinfo(arcname=rel, fileobj=fh)
            if info.size > max_file or kept + info.size > max_bytes:
                skipped.append(rel)
                return
            tar.addfile(info, fh)
            kept += info.size

    try:
        with tarfile.open(part, "w", format=tarfile.PAX_FORMAT) as tar:
            for kind, path, rel in home_entries(src):
                if kind == "env":
                    environments.append((path, rel))
                else:
                    add(tar, kind, path, rel)
            for path, rel in environments:
                inside = list(home_entries(src, rel, environments=False))
                sizes = [_size(p) for k, p, _r in inside if k == "file"]
                if max(sizes, default=0) > max_file or kept + sum(sizes) > max_bytes:
                    skipped.append(f"{rel}/ (a Python environment: install it again)")
                    continue
                tar.add(path, rel, recursive=False)
                for kind, p, r in inside:
                    add(tar, kind, p, r)
    except BaseException:
        # Half an archive is of no use and takes room in the owner's storage.
        try:
            os.remove(part)
        except OSError:
            pass
        raise
    os.replace(part, final)
    return kept, skipped


def save_after(folder):
    """When the next try to keep the home in ``folder`` may start (0: now)."""
    try:
        with open(os.path.join(folder, SAVE_STATE), encoding="utf-8") as fh:
            return float(json.load(fh).get("after", 0))
    except (OSError, ValueError, TypeError, AttributeError):
        return 0.0


def saved_note(session, skipped, max_file_gb, max_gb):
    lines = [
        f"Files of session {session.get('id')} ({session.get('what', '')}),",
        f"kept in {ARCHIVE} when it ended. «Continue» on the portal's Sessions",
        "page starts a new session with them in its home. To open them",
        f"yourself: tar -xf {ARCHIVE}. This folder is yours: delete it",
        "whenever you like.",
    ]
    if skipped:
        lines += [
            "",
            f"Not kept (over {max_file_gb:g} GB each, over {max_gb:g} GB in all,",
            "or not readable):",
        ] + [f"  {p}" for p in skipped[:200]]
    return "\n".join(lines) + "\n"


def shared_folders(session, roots):
    """The folders the portal asks to share with ``session`` that may be
    shared: [(name, real path)], each an existing folder under one of
    ``roots`` (real paths too), with a name fit for ~/groups, once. The
    portal is trusted with whom, never with where: anything else is left
    out, so a portal that is wrong (or broken into) mounts nothing else."""
    allowed = [os.path.realpath(r) for r in roots if r and os.path.isabs(r)]
    out, names = [], set()
    for item in (session.get("shared") or [])[:MAX_SHARED]:
        if not isinstance(item, dict):
            continue
        name, path = str(item.get("name") or ""), str(item.get("path") or "")
        if not SHARED_NAME.match(name) or name in names or not os.path.isabs(path):
            continue
        real = os.path.realpath(path)
        if not os.path.isdir(real):
            continue
        if not any(real == root or real.startswith(root + os.sep) for root in allowed):
            continue
        names.add(name)
        out.append((name, real))
    return out


def lab_script(session, shared=()):
    lines = [
        "set -e",
        '[ -d /lab/storage ] && ln -sfn /lab/storage "$HOME/storage" || true',
        # Named so that nobody takes it for a folder to save in (it is read
        # only); homes of 1.1.0 still have the old link.
        '[ -L "$HOME/models" ] && rm -f "$HOME/models" || true',
        'ln -sfn /lab/models "$HOME/models-readonly"',
    ]
    if shared:
        # The groups' folders, read only, each as ~/groups/<name>.
        lines.append('mkdir -p "$HOME/groups"')
        lines += [f'ln -sfn /lab/groups/{n} "$HOME/groups/{n}"' for n in shared]
    restore = session.get("restore")
    if restore and re.fullmatch(r"session-\d{1,10}", str(restore)):
        # Continuing an earlier session: its kept files come back, once, as
        # the owner (root cannot read storage). Small homes, so before the
        # lab starts; the session shows "starting" meanwhile.
        past = f"/lab/storage/{PAST}/{restore}"
        # Kept as one archive since 1.16.0; a folder kept before is copied.
        lines.append(
            'if [ ! -e "$HOME/.spark-restored" ]; then'
            f' if [ -f "{past}/{ARCHIVE}" ]; then'
            f' tar -xf "{past}/{ARCHIVE}" -C "$HOME" 2>/dev/null || true;'
            f' elif [ -d "{past}" ]; then'
            f' cp -a "{past}/." "$HOME/" 2>/dev/null || true;'
            ' rm -f "$HOME/README.txt"; fi; fi'
        )
        lines.append('touch "$HOME/.spark-restored"')
    if session.get("model"):
        lines.append(
            "python -c 'import openai' 2>/dev/null || pip install --user -q openai || true"
        )
    # Python only looks in ~/.local for packages when the folder is there
    # as the kernel starts: without it, a first `%pip install` is not seen.
    lines.append(
        "mkdir -p \"$(python -c 'import site; print(site.getusersitepackages())')\""
        " || true"
    )
    lines.append(
        "exec jupyter lab --ip=0.0.0.0 --port=8888 --no-browser"
        f" --ServerApp.base_url=/console/{session['id']}/"
        " --ServerApp.root_dir=\"$HOME\" --ServerApp.allow_origin='*'"
        " --ServerApp.allow_remote_access=True --ServerApp.trust_xheaders=True"
        ' --ServerApp.terminado_settings=\'{"shell_command": ["/bin/bash", "-l"]}\''
    )
    return "\n".join(lines)


# -- the machine ------------------------------------------------------------


#: What went wrong and the portal has not heard about yet: at most this many
#: are kept while it does not answer, and this many go in each report.
MAX_PROBLEMS = 50
PROBLEMS_PER_REPORT = 20
PROBLEM_LINES = 80
#: The same problem again within this many seconds is not told twice.
PROBLEM_QUIET = 600


def tail(text, lines=PROBLEM_LINES):
    return "\n".join((text or "").splitlines()[-lines:])[-8000:]


def log(message):
    print(message, file=sys.stderr, flush=True)


def docker(*args, timeout=60):
    try:
        res = subprocess.run(
            ["docker", *args],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return res.returncode, res.stdout + res.stderr
    except (OSError, subprocess.TimeoutExpired) as e:
        return 1, str(e)


def present():
    _, out = docker(
        "ps",
        "-a",
        "--filter",
        f"label={LABEL}",
        "--format",
        '{{.Names}}\t{{.Label "' + LABEL + '"}}\t{{.State}}',
    )
    return parse_ps(out)


def write_env(path, values):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as fh:
        for k, v in values.items():
            if v:
                fh.write(f"{k}={v}\n")


class Installer:
    """Puts the models the portal wants on this machine's disk, one at a
    time and the ones a session waits for first: copied from another machine
    that has the model, over the machines' own link, or else downloaded from
    the Hub. Before downloading, it checks a runtime here can serve the
    model: one none can is not downloaded at all. What fails is tried again
    later (INSTALL_RETRY), and the admin hears of it."""

    def __init__(self, agent):
        self.agent = agent
        self.lock = threading.Lock()
        #: By lowercase name: state (copying, downloading, failed,
        #: unsupported), done and total bytes, source, error, tries, after.
        self.states = {}
        self.order = []
        self.thread = None
        self.current = None

    def want(self, urgent, rest):
        """The models wanted here, ``urgent`` (sessions on now) first."""
        seen, order = set(), []
        for name in list(urgent) + list(rest):
            if isinstance(name, str) and NAME.match(name) and name.lower() not in seen:
                seen.add(name.lower())
                order.append(name)
        with self.lock:
            self.order = order[:500]

    def busy(self):
        return self.thread is not None and self.thread.is_alive()

    def state(self, name):
        with self.lock:
            state = dict(self.states.get(name.lower()) or {})
        if state.get("state") == "downloading":
            got = blob_bytes(split_name(name)[0], MODELS) - state.get("baseline", 0)
            state["done"] = max(0, min(got, state.get("total") or got))
        return state

    def report(self):
        """What is being installed or could not be, for the portal."""
        with self.lock:
            names = list(self.states)
        out = {}
        for key in names:
            state = self.state(key)
            out[key] = {
                k: state.get(k)
                for k in ("state", "done", "total", "source", "error")
                if state.get(k) not in (None, "")
            }
        return out

    def tick(self, here=None, now=None):
        """Begin installing the next model wanted and not here, unless one is
        being installed."""
        if self.busy():
            return
        now = time.monotonic() if now is None else now
        here = {n.lower() for n in (cached_models(MODELS) if here is None else here)}
        with self.lock:
            for key in [k for k in self.states if k in here]:
                del self.states[key]
            order = list(self.order)
        for name in order:
            key = name.lower()
            if key in here:
                continue
            with self.lock:
                state = self.states.get(key) or {}
            if state.get("state") in ("failed", "unsupported") and now < state.get(
                "after", 0
            ):
                continue
            self.current = name
            self.thread = threading.Thread(
                target=self.install, args=(name,), daemon=True
            )
            self.thread.start()
            return

    def _set(self, name, **values):
        with self.lock:
            state = self.states.setdefault(name.lower(), {})
            state.update(values)

    def _add(self, name):
        def progress(n):
            with self.lock:
                state = self.states.setdefault(name.lower(), {})
                state["done"] = state.get("done", 0) + n

        return progress

    def install(self, name):
        with self.lock:
            tries = (self.states.get(name.lower()) or {}).get("tries", 0)
        began = time.monotonic()
        self._set(
            name,
            state="checking",
            done=0,
            total=0,
            source="",
            error="",
            tries=tries,
            began=began,
        )
        try:
            if not self.from_peers(name):
                self.from_hub(name)
            if not installed(name, MODELS):
                raise OSError("its files are not all there after installing it")
            log(f"spark-sessions: {name} installed in {time.monotonic() - began:.0f}s")
            with self.lock:
                self.states.pop(name.lower(), None)
        except Unsupported as e:
            self._set(
                name,
                state="unsupported",
                error=str(e)[:300],
                after=time.monotonic() + INSTALL_RETRY[-1],
            )
            log(f"spark-sessions: {name} is not installed: {e}")
            self.agent.problem("unsupported", f"{name}: {e}", model=name)
        except Exception as e:
            wait = INSTALL_RETRY[min(tries, len(INSTALL_RETRY) - 1)]
            self._set(
                name,
                state="failed",
                error=f"{e}"[:300],
                tries=tries + 1,
                after=time.monotonic() + wait,
            )
            log(f"spark-sessions: could not install {name} ({type(e).__name__}: {e})")
            self.agent.problem(
                "install",
                f"{name}: {type(e).__name__}: {e}",
                traceback.format_exc(),
                model=name,
            )
        finally:
            self.current = None

    def from_peers(self, name):
        """Copy the model from the first other machine that has it all."""
        for peer in self.agent.peers:
            try:
                manifest = self.agent.peer_get(peer, "/v1/model", name)
            except (OSError, ValueError):
                continue
            if not isinstance(manifest, dict) or not manifest.get("files"):
                continue
            total = sum(int(f.get("size") or 0) for f in manifest["files"])
            self.room(split_name(name)[0], total)
            self._set(
                name,
                state="copying",
                source=f"machine {peer}",
                total=total,
                began=time.monotonic(),
                done=0,
            )
            copy_from_peer(
                manifest,
                lambda rel: self.agent.peer_open(peer, name, rel),
                MODELS,
                self._add(name),
            )
            return True
        return False

    def from_hub(self, name):
        facts = modelspec.facts_on_hub(name, self.agent.hf_token)
        runtime, why = modelspec.choose(self.agent.runtimes_now(), facts)
        if runtime is None:
            raise Unsupported(why)
        repo, _quant, revision = split_name(name)
        self.room(repo, facts["bytes"])
        image = next(
            (r["image"] for r in self.agent.runtimes if r.get("family") == "vllm"), ""
        )
        if not image:
            raise OSError("no image here to download with")
        os.makedirs(ROOT, mode=0o711, exist_ok=True)
        env_file = os.path.join(ROOT, "install.env")
        write_env(
            env_file,
            {
                "HF_TOKEN": self.agent.hf_token,
                "HF_HUB_DISABLE_PROGRESS_BARS": "1",
                "HF_HUB_DISABLE_TELEMETRY": "1",
            },
        )
        baseline = blob_bytes(repo, MODELS)
        self._set(
            name,
            state="downloading",
            source="the Hub",
            total=facts["bytes"],
            baseline=baseline,
            began=time.monotonic(),
            done=0,
        )
        container = "spark-install-" + hashlib.sha1(name.encode()).hexdigest()[:12]
        payload = {
            "repo": repo,
            "revision": revision or "main",
            "files": [glob_escape(f) for f in sorted(facts["files"])],
        }
        args = [
            "docker",
            "run",
            "--rm",
            "--name",
            container,
            "--env-file",
            env_file,
            "-v",
            f"{MODELS}:/root/.cache/huggingface",
            "--entrypoint",
            "python3",
            image,
            "-c",
            HUB_DOWNLOAD,
            json.dumps(payload),
        ]
        docker("rm", "-f", container)
        proc = subprocess.Popen(
            args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        last, moved = baseline, time.monotonic()
        while proc.poll() is None:
            time.sleep(5)
            now_bytes = blob_bytes(repo, MODELS)
            if now_bytes != last:
                last, moved = now_bytes, time.monotonic()
            elif time.monotonic() - moved > INSTALL_STALL:
                docker("rm", "-f", container)
                proc.wait(timeout=60)
                raise OSError(f"the download stopped for {INSTALL_STALL // 60} minutes")
        out = proc.stdout.read() if proc.stdout else ""
        if proc.returncode != 0:
            raise OSError(last_words(out) or f"the download exited {proc.returncode}")

    def room(self, repo, total):
        """Refuse an install that would leave the disk with less than
        INSTALL_SPARE_GIB free."""
        try:
            free = shutil.disk_usage(MODELS).free
        except OSError:
            return
        need = max(total - blob_bytes(repo, MODELS), 0) + INSTALL_SPARE_GIB * GIB
        if free < need:
            raise OSError(
                f"no room: {need / GIB:.0f} GiB needed, {free / GIB:.0f} GiB free"
            )


class Unsupported(Exception):
    """No runtime here can serve the model: the reason is the message."""


class PeerHandler(http.server.BaseHTTPRequestHandler):
    """The installed models, for the other machines to copy (GET only, with
    the agent token): /v1/model?name= says what to copy (404 when the model
    is not all here) and /v1/file?name=&path= sends one of its files."""

    agent = None
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def _send(self, code, body=b"", kind="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        token = self.agent.token if self.agent else ""
        scheme, _, given = self.headers.get("Authorization", "").partition(" ")
        if (
            not token
            or scheme.lower() != "bearer"
            or not hmac.compare_digest(given.strip().encode(), token.encode())
        ):
            return self._send(401)
        url = urllib.parse.urlsplit(self.path)
        query = urllib.parse.parse_qs(url.query)
        name = (query.get("name") or [""])[0]
        manifest = peer_manifest(name, MODELS) if NAME.match(name) else None
        if manifest is None:
            return self._send(404)
        if url.path == "/v1/model":
            return self._send(200, json.dumps(manifest).encode())
        if url.path != "/v1/file":
            return self._send(404)
        rel = (query.get("path") or [""])[0]
        item = next((f for f in manifest["files"] if f["path"] == rel), None)
        if item is None:
            return self._send(404)
        repo, _quant, revision = split_name(name)
        path = os.path.join(snapshot_dir(repo, revision, MODELS) or "", rel)
        with open(path, "rb") as fh:
            size = os.fstat(fh.fileno()).st_size
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(size))
            self.end_headers()
            self.wfile.flush()
            sent = 0
            while sent < size:
                n = os.sendfile(
                    self.connection.fileno(), fh.fileno(), sent, size - sent
                )
                if n == 0:
                    break
                sent += n


class Agent:
    def __init__(self, env):
        self.node = int(env.get("SPARK_AGENT_NODE", "0") or 0)
        self.url = env.get("SPARK_SESSIONS_URL") or sessions_url(
            env.get("SPARK_AGENT_URL", ""), self.node
        )
        self.token = env.get("SPARK_AGENT_TOKEN", "")
        self.address = env.get("SPARK_SESSIONS_ADDRESS", "")
        self.hf_token = env.get("HF_TOKEN", "")
        self.max_len = env.get("SPARK_SESSIONS_MAX_MODEL_LEN", "32768")
        # The images run in UTC; people read the time in Madrid.
        self.tz = env.get("SPARK_SESSIONS_TZ", "Europe/Madrid")
        #: The model servers and the options some models need (data), and
        #: what each server's image can serve, read from it (by runtime name).
        self.runtimes, self.rules = modelspec.load_runtimes(
            env.get("SPARK_SESSIONS_RUNTIMES") or RUNTIMES, env
        )
        self.caps = {}
        self.caps_file = os.path.join(ROOT, "capabilities.json")
        try:
            with open(self.caps_file) as fh:
                self.caps_by_image = dict(json.load(fh))
        except (OSError, ValueError, TypeError):
            self.caps_by_image = {}
        #: What the portal last heard of each runtime, and when: its
        #: capabilities go again when they change, or half an hour later
        #: (in case the portal lost them).
        self.caps_sent = {}
        self.probing = None
        self.next_probe = 0.0
        #: The models the portal wants on the disks, and their installs.
        self.desired = []
        self.installer = Installer(self)
        #: Sessions whose model no runtime here can serve, and why.
        self.unsupported = {}
        #: The machines' own link: this machine's address on it and the
        #: others'.
        self.link = env.get("SPARK_SESSIONS_LINK", "").strip()
        self.peers = [
            p.strip()
            for p in env.get("SPARK_SESSIONS_PEERS", "").split(",")
            if p.strip()
        ]
        self.peer_port = int(env.get("SPARK_SESSIONS_PEER_PORT") or PEER_PORT)
        self.lab_image = env.get(
            "SPARK_SESSIONS_LAB_IMAGE", "nvcr.io/nvidia/pytorch:26.09-py3"
        )
        #: Where a group's data may be (SHARED_ROOTS): nothing outside.
        self.shared_roots = [
            r.strip()
            for r in env.get("SPARK_SESSIONS_SHARED_ROOTS", "").split(",")
            if r.strip()
        ]
        self.interval = max(float(env.get("SPARK_SESSIONS_INTERVAL", "10") or 10), 3.0)
        self.wanted = []
        #: Nothing is removed before the portal has answered once: a machine
        #: that boots while the portal is down keeps its sessions.
        self.heard = False
        #: The cache goes with the report once a minute, not every cycle.
        self.next_cache = 0.0
        self.max_save = float(env.get("SPARK_SESSIONS_SAVE_GB", "10") or 10)
        self.max_file = float(env.get("SPARK_SESSIONS_SAVE_FILE_GB", "2") or 2)
        #: How long one try to keep a home may take.
        self.save_hours = float(env.get("SPARK_SESSIONS_SAVE_HOURS", "2") or 2)
        #: Homes being copied to storage (session ids), and the copies done
        #: that the portal has not heard about yet.
        self.saving = set()
        self.saved = []
        self.lock = threading.Lock()
        #: What went wrong, for the admin (sent with the next report), and
        #: the model servers whose failure is already in it.
        self.problems = []
        self.told = set()
        self.mining_checked = float("-inf")
        #: Since when the GPU runs flat out with no code session, and
        #: whether the admin heard of it already.
        self.gpu_checked = float("-inf")
        self.busy_since = None
        self.busy_told = False
        self.last_told = {}
        #: Models starting: when each container started and the most shown
        #: of its progress (it never goes back).
        self.started_at = {}
        self.shown = {}
        #: What each code lab uses now (session id to its report's fields).
        self.memory = {}
        #: Helpers (HELPERS): the modules installed, the ask each one runs
        #: for in each lab, the (lab, helper) looked at once since this agent
        #: started, and what to report, all by (session id, name).
        self.helpers = load_helpers(env.get("SPARK_SESSIONS_HELPERS") or HELPERS)
        self.helper_asks = {}
        self.helper_looked = set()
        self.helper_states = {}
        self.timings_file = os.path.join(ROOT, "start-times.json")
        try:
            with open(self.timings_file) as fh:
                self.timings = {str(k): float(v) for k, v in json.load(fh).items()}
        except (OSError, ValueError, AttributeError):
            self.timings = {}
        #: Starts that had to download the model first: seconds and GiB.
        self.firsts_file = os.path.join(ROOT, "first-start-times.json")
        try:
            with open(self.firsts_file) as fh:
                self.firsts = {
                    str(k): [float(v[0]), float(v[1])] for k, v in json.load(fh).items()
                }
        except (OSError, ValueError, AttributeError, TypeError, IndexError, KeyError):
            self.firsts = {}
        #: Models whose weights fastsafetensors could not read: they load
        #: the usual way from then on.
        #: The model being rewritten in pieces (a thread), when to look for
        #: the next, and those that could not be.
        self.splitting = None
        self.next_split = 0.0
        self.guarded = False
        self.next_guard = 0.0
        self.split_failed = set()
        self.plain_file = os.path.join(ROOT, "plain-load.json")
        try:
            with open(self.plain_file) as fh:
                self.plain = {str(m) for m in json.load(fh)}
        except (OSError, ValueError, TypeError):
            self.plain = set()

    # portal

    def guard(self, force=False):
        """Whether the labs' network and rules are in place; looked at once
        a minute, or now if ``force`` and the last look found them missing.
        No lab starts without them."""
        now = time.monotonic()
        if now < self.next_guard and (self.guarded or not force):
            return self.guarded
        self.next_guard = now + GUARD_CHECK
        wrong = guard_labs(self.address)
        if wrong:
            log(f"spark-sessions: {wrong}")
            self.problem("agent", f"labs not started: {wrong}")
        self.guarded = not wrong
        return self.guarded

    def problem(self, kind, summary, detail="", session=None, model=None):
        """Keep something that went wrong for the admin to see."""
        entry = {"kind": kind, "summary": str(summary).strip()[-300:]}
        if detail:
            entry["detail"] = tail(detail)
        if session is not None:
            entry["id"] = int(session["id"])
            model = model or session.get("model")
        if model:
            entry["model"] = model
        key = (kind, entry["summary"], entry.get("id"), model)
        now = time.monotonic()
        with self.lock:
            if now - self.last_told.get(key, -PROBLEM_QUIET) < PROBLEM_QUIET:
                return
            self.last_told = {
                k: t for k, t in self.last_told.items() if now - t < PROBLEM_QUIET
            }
            self.last_told[key] = now
            self.problems.append(entry)
            del self.problems[:-MAX_PROBLEMS]

    def talk(self, reports):
        payload = {"sessions": reports}
        with self.lock:
            saved = list(self.saved)
            problems = self.problems[:PROBLEMS_PER_REPORT]
        if saved:
            payload["saved"] = saved
        if problems:
            payload["problems"] = problems
        if time.monotonic() >= self.next_cache:
            payload["cached"] = cached_models()
            payload["start_times"] = dict(self.timings)
            payload["first_starts"] = {m: v[0] for m, v in self.firsts.items()}
            sizes = {m: v[1] for m, v in self.firsts.items() if v[1] > 0}
            for model in set(self.timings) | set(payload["cached"]):
                gib = sizes.get(model) or snapshot_gib(model)
                if gib > 0:
                    sizes[model] = round(gib, 1)
            payload["sizes"] = sizes
            payload["images"] = {"lab": self.lab_image}
            for runtime in self.runtimes:
                payload["images"][runtime["name"].replace("-", "_")] = runtime["image"]
            payload["runtimes"] = self.runtime_report()
            payload["installing"] = self.installer.report()
            self.next_cache = time.monotonic() + 60
        body = json.dumps(payload).encode()
        req = urllib.request.Request(
            self.url,
            data=body,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.token}",
                "User-Agent": f"spark-sessions/{VERSION}",
            },
        )
        with urllib.request.urlopen(req, timeout=8) as res:
            answer = json.loads(res.read() or b"{}")
        with self.lock:
            self.saved = [s for s in self.saved if s not in saved]
            self.problems = [p for p in self.problems if p not in problems]
        for entry in payload.get("runtimes") or []:
            if entry.get("capabilities"):
                self.caps_sent[entry["name"]] = (
                    _fingerprint(entry["capabilities"]),
                    time.monotonic(),
                )
        models = answer.get("models")
        # An older portal sends no models: the sessions' own, then.
        return answer.get("sessions") or [], models if isinstance(
            models, list
        ) else None

    # containers

    def folder(self, session):
        return os.path.join(ROOT, str(int(session["id"])))

    def runtimes_now(self):
        """The runtimes, each with what its image can serve (None until it
        has been read)."""
        return [dict(r, capabilities=self.caps.get(r["name"])) for r in self.runtimes]

    def image(self, name):
        return next((r["image"] for r in self.runtimes if r["name"] == name), "")

    def probe(self):
        """Read, in the background, what each runtime's image can serve:
        once per image (kept on the disk by image id), and again an hour
        later in case an image changed."""
        if self.probing and self.probing.is_alive():
            return
        if time.monotonic() < self.next_probe:
            return
        self.next_probe = time.monotonic() + 3600
        self.probing = threading.Thread(target=self.probe_all, daemon=True)
        self.probing.start()

    def probe_all(self):
        for runtime in self.runtimes:
            name, image = runtime["name"], runtime["image"]
            try:
                code, image_id = docker(
                    "image", "inspect", "--format", "{{.Id}}", image
                )
                if code != 0:
                    log(f"spark-sessions: pulling {image}")
                    code, out = docker("pull", image, timeout=3 * 3600)
                    if code != 0:
                        raise OSError(last_words(out) or "docker pull failed")
                    code, image_id = docker(
                        "image", "inspect", "--format", "{{.Id}}", image
                    )
                image_id = image_id.strip()
                caps = self.caps_by_image.get(image_id)
                if not caps:
                    probe = PROBES.get(runtime.get("family"))
                    if probe is None:
                        continue
                    caps = probe(image)
                    self.caps_by_image[image_id] = caps
                    keep(self.caps_file, self.caps_by_image)
                    log(f"spark-sessions: {name} {caps.get('version', '')} read")
                self.caps[name] = caps
            except Exception as e:
                log(f"spark-sessions: could not read what {name} serves ({e})")
                self.problem(
                    "runtime",
                    f"{name}: {type(e).__name__}: {e}",
                    traceback.format_exc(),
                )

    def runtime_report(self):
        """The runtimes for the portal: their capabilities when they changed
        since it last heard them, or it heard them CAPS_AGAIN ago."""
        out = []
        for runtime in self.runtimes_now():
            caps = runtime.get("capabilities")
            entry = {
                k: runtime.get(k)
                for k in ("name", "label", "family", "serves", "image")
            }
            entry["version"] = (caps or {}).get("version")
            sent, when = self.caps_sent.get(runtime["name"]) or ("", 0.0)
            if caps and (
                sent != _fingerprint(caps) or time.monotonic() - when > CAPS_AGAIN
            ):
                entry["capabilities"] = caps
            out.append(entry)
        return out

    # the other machines

    def peer_url(self, peer, path, name, rel=None):
        query = {"name": name}
        if rel is not None:
            query["path"] = rel
        host = f"[{peer}]" if ":" in peer else peer
        return f"http://{host}:{self.peer_port}{path}?{urllib.parse.urlencode(query)}"

    def peer_open(self, peer, name, rel=None, path="/v1/file", timeout=60):
        req = urllib.request.Request(
            self.peer_url(peer, path, name, rel),
            headers={"Authorization": f"Bearer {self.token}"},
        )
        return urllib.request.urlopen(req, timeout=timeout)

    def peer_get(self, peer, path, name):
        """What another machine answers about a model (None when it does
        not have it)."""
        try:
            with self.peer_open(peer, name, path=path, timeout=10) as res:
                return json.loads(res.read(8 * 2**20))
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            raise

    def serve_peers(self):
        """Serve the installed models to the other machines, on the link."""
        if not self.link:
            return None
        handler = type("Handler", (PeerHandler,), {"agent": self})
        server = http.server.ThreadingHTTPServer((self.link, self.peer_port), handler)
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        log(
            f"spark-sessions: models served to the other machines on {self.link}:{self.peer_port}"
        )
        return server

    def start(self, name, session):
        sid = int(session["id"])
        self.started_at.pop(name, None)
        self.told.discard(name)
        folder = self.folder(session)
        os.makedirs(folder, mode=0o700, exist_ok=True)
        common = [
            "run",
            "-d",
            "--name",
            name,
            "--label",
            f"{LABEL}={sid}",
            "--restart",
            "no",
            # Out of memory, the kernel takes a session before the machine's
            # own services (its network among them).
            "--oom-score-adj",
            "1000",
        ]
        if name.endswith("-model"):
            env_file = os.path.join(folder, "model.env")
            model = session["model"]
            facts = local_facts(model, MODELS)
            if facts is None:
                # It is started once installed (cycle); here only by mistake.
                log(f"spark-sessions: {model} is not installed, {name} waits")
                return
            runtime, why = modelspec.choose(self.runtimes_now(), facts)
            if runtime is None:
                self.refuse(session, why)
                return
            spec = model_command(
                session,
                self.max_len,
                runtime,
                facts,
                self.rules,
                MODELS,
                fast=model not in self.plain,
            )
            secrets = {"HF_TOKEN": self.hf_token, "TZ": self.tz, **spec["env"]}
            secrets[spec["key"]] = session["api_key"]
            write_env(env_file, secrets)
            log(f"spark-sessions: {model} on {runtime['name']} ({spec['image']})")
            args = (
                common
                + [
                    "--device",
                    "nvidia.com/gpu=all",
                    "--ipc=host",
                    "--env-file",
                    env_file,
                ]
                + spec["mounts"]
                + spec["entry"]
                + [
                    "-p",
                    f"{self.address}:{int(session['model_port'])}:8000",
                    spec["image"],
                ]
                + spec["args"]
            )
        else:
            if not self.guard(force=True):
                return
            user = session["user"]
            uid = int(session.get("uid") or NOBODY_UID)
            shared = shared_folders(session, self.shared_roots)
            home = os.path.join(folder, "home")
            fresh = not os.path.isdir(home)
            os.makedirs(home, exist_ok=True)
            os.chown(folder, 0, 0)
            os.chmod(folder, 0o711)
            os.chown(home, uid, uid)
            os.chmod(home, 0o700)
            with open(os.path.join(folder, "owner.json"), "w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "id": sid,
                        "user": user,
                        "uid": session.get("uid"),
                        "what": session.get("model") or "JupyterLab",
                    },
                    fh,
                )
            passwd, group = identity_files(user, uid)
            for etc, text in (("passwd", passwd), ("group", group)):
                with open(os.path.join(folder, etc), "w", encoding="utf-8") as fh:
                    fh.write(text)
                os.chmod(os.path.join(folder, etc), 0o644)
            for rel, value in LAB_SETTINGS.items():
                path = os.path.join(home, ".jupyter", "lab", "user-settings", rel)
                if not os.path.exists(path):
                    os.makedirs(os.path.dirname(path), exist_ok=True)
                    with open(path, "w", encoding="utf-8") as fh:
                        json.dump(value, fh)
                    walk = os.path.dirname(path)
                    while walk != home:
                        os.chown(walk, uid, uid)
                        walk = os.path.dirname(walk)
                    os.chown(path, uid, uid)
            if fresh and not (session.get("uid") and session.get("restore")):
                notebook = os.path.join(home, "Welcome.ipynb")
                with open(notebook, "w", encoding="utf-8") as fh:
                    json.dump(
                        welcome_notebook(
                            session,
                            () if session.get("model") else local_models(),
                            [n for n, _real in shared],
                        ),
                        fh,
                        ensure_ascii=False,
                        indent=1,
                    )
                os.chown(notebook, uid, uid)
            env_file = os.path.join(folder, "lab.env")
            values = {
                "HOME": f"/home/{user}",
                "USER": user,
                "JUPYTER_TOKEN": session["console_token"],
                "PIP_DISABLE_PIP_VERSION_CHECK": "1",
                "TZ": self.tz,
            }
            if session.get("model"):
                values.update(
                    {
                        "OPENAI_BASE_URL": f"http://{self.address}:{int(session['model_port'])}/v1",
                        "OPENAI_API_KEY": session["api_key"],
                        "MODEL": session["model"],
                    }
                )
            write_env(env_file, values)
            args = (
                common
                + LAB_LIMITS
                + [
                    "--user",
                    f"{uid}:{uid}",
                    "--env-file",
                    env_file,
                    "-w",
                    f"/home/{user}",
                    "-v",
                    f"{home}:/home/{user}",
                    "-v",
                    f"{MODELS}/hub:/lab/models:ro",
                    "-v",
                    f"{os.path.join(folder, 'passwd')}:/etc/passwd:ro",
                    "-v",
                    f"{os.path.join(folder, 'group')}:/etc/group:ro",
                    "--network",
                    LAB_NETWORK,
                    "-p",
                    f"{self.address}:{int(session['console_port'])}:8888",
                    "--shm-size",
                    "8g",
                ]
            )
            own = os.path.join(STORAGE, user)
            if session.get("uid") and os.path.isdir(own):
                # Only the owner's folder: the others' names stay unseen.
                args += ["-v", f"{own}:/lab/storage"]
            for shared_name, real in shared:
                args += ["-v", f"{real}:/lab/groups/{shared_name}:ro"]
            if session.get("mode") == "code":
                args += ["--device", "nvidia.com/gpu=all"]
            args += ["--memory", f"{lab_memory_gb(session)}g"]
            args += [
                self.lab_image,
                "bash",
                "-c",
                lab_script(session, [n for n, _real in shared]),
            ]
        code, out = docker(*args, timeout=120)
        if code != 0:
            log(f"spark-sessions: could not start {name}: {out.strip()[-300:]}")
            words = last_words(out) or out.strip()[-200:] or "docker run"
            self.problem("start", f"{name}: {words}", out, session)
        else:
            log(f"spark-sessions: started {name}")

    def refuse(self, session, why):
        """No runtime here can serve the session's model: the session is
        told why (it fails at once), and the admin too, once."""
        sid = int(session["id"])
        if sid not in self.unsupported:
            self.problem("unsupported", why, session=session)
        self.unsupported[sid] = why

    def remove(self, name):
        if name.endswith("-lab"):
            # Its helpers undo what they did outside the lab before it goes.
            sid = int(name.split("-")[1][1:])
            for helper in list(self.helpers):
                self.stop_helper(helper, name)
                self.forget_helper(sid, helper)
        docker("rm", "-f", name)
        self.started_at.pop(name, None)
        self.shown.pop(name, None)
        self.told.discard(name)
        log(f"spark-sessions: removed {name}")

    def as_owner(self, uid, *args, timeout=3600):
        """Run this file again as ``uid`` (storage is NFS with root_squash:
        root cannot write there, the owner can). Whether it went well, and
        what it said on stderr."""
        try:
            done = subprocess.run(
                [sys.executable, os.path.abspath(__file__), *map(str, args)],
                user=uid,
                group=uid,
                extra_groups=[],
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            said = f"it did not finish in {timeout / 3600:g} h"
            log(f"spark-sessions: {args[0]} as {uid}: {said}")
            return False, said
        except (OSError, subprocess.SubprocessError) as e:
            log(f"spark-sessions: {args[0]} as {uid} failed: {e}")
            return False, str(e)
        if done.returncode != 0:
            log(f"spark-sessions: {args[0]} as {uid}: {done.stderr.strip()[-300:]}")
        return done.returncode == 0, done.stderr

    def save_then_delete(self, sid, folder):
        """Keep the home of a session that is over in its owner's storage,
        then delete its folder. Without an owner with storage it is only
        deleted. A home that could not be kept is not deleted (see
        SAVE_TRIES)."""
        try:
            try:
                with open(os.path.join(folder, "owner.json"), encoding="utf-8") as fh:
                    owner = json.load(fh)
            except (OSError, ValueError):
                owner = {}
            home = os.path.join(folder, "home")
            uid, user = owner.get("uid"), owner.get("user")
            if uid and user and not os.path.isdir(STORAGE):
                # The storage is not there (not mounted): whether the owner
                # has a folder in it cannot be told, so nothing is deleted.
                self.save_failed(sid, folder, f"{STORAGE} cannot be reached")
                return
            if uid and user and os.path.isdir(os.path.join(STORAGE, user)):
                dst = past_folder(user, sid)
                ok, said = self.as_owner(
                    int(uid),
                    "save",
                    home,
                    dst,
                    int(self.max_save * 2**30),
                    int(self.max_file * 2**30),
                    json.dumps(owner),
                    timeout=self.save_hours * 3600,
                )
                if not ok:
                    self.save_failed(sid, folder, said or dst)
                    return
                with self.lock:
                    self.saved.append({"id": sid, "folder": f"{PAST}/session-{sid}"})
                log(f"spark-sessions: kept session {sid} in {dst}")
            shutil.rmtree(folder, ignore_errors=True)
            log(f"spark-sessions: deleted the files of session {sid}")
        finally:
            with self.lock:
                self.saving.discard(sid)

    def save_failed(self, sid, folder, said):
        """A home that could not be kept: it is tried again later, or, after
        SAVE_TRIES tries, its folder is set aside as <id>.unsaved. Its files
        stay on the machine either way, and the admin is told."""
        state = os.path.join(folder, SAVE_STATE)
        try:
            with open(state, encoding="utf-8") as fh:
                tries = int(json.load(fh).get("tries", 0))
        except (OSError, ValueError, TypeError, AttributeError):
            tries = 0
        tries += 1
        lines = str(said).strip().splitlines()
        why = (lines[-1] if lines else "it failed")[:120]
        if tries < SAVE_TRIES:
            wait = SAVE_RETRY * tries
            keep(state, {"tries": tries, "after": time.time() + wait})
            summary = (
                f"The home could not be kept yet ({why}). Its files stay on "
                f"the machine; try {tries + 1} of {SAVE_TRIES} in {wait // 60} min."
            )
        else:
            aside = f"{folder}.unsaved"
            try:
                os.rename(folder, aside)
            except OSError:
                aside = folder
                keep(state, {"tries": tries, "after": time.time() + 365 * 86400})
            summary = (
                f"The home could not be kept after {SAVE_TRIES} tries ({why}). "
                f"Its files stay on the machine in {aside}."
            )
        log(f"spark-sessions: session {sid}: {summary}")
        self.problem("save", summary, str(said), {"id": sid})

    def tidy(self, wanted_ids):
        """Keep and delete the folders of sessions that are over, each in
        its own thread: a big home takes a while over the network."""
        try:
            entries = os.listdir(ROOT)
        except OSError:
            return
        for entry in entries:
            if not entry.isdigit() or int(entry) in wanted_ids:
                continue
            sid = int(entry)
            if save_after(os.path.join(ROOT, entry)) > time.time():
                continue
            with self.lock:
                if sid in self.saving:
                    continue
                self.saving.add(sid)
            threading.Thread(
                target=self.save_then_delete,
                args=(sid, os.path.join(ROOT, entry)),
                daemon=True,
            ).start()

    # health

    def http_ok(self, url, headers=None):
        req = urllib.request.Request(url, headers=headers or {})
        try:
            with urllib.request.urlopen(req, timeout=3) as res:
                return 200 <= res.status < 300
        except (urllib.error.URLError, OSError, ValueError):
            return False

    def report(self, session, containers):
        sid = int(session["id"])
        out = {"id": sid, "model": None, "console": "starting", "detail": ""}
        lab = containers.get(f"spark-s{sid}-lab")
        if (
            lab
            and lab[1]
            and self.http_ok(
                f"http://{self.address}:{int(session['console_port'])}/console/{sid}/api/status",
                {"Authorization": f"token {session['console_token']}"},
            )
        ):
            out["console"] = "ready"
        out.update(self.memory.get(sid, {}))
        helpers = {}
        for (of, helper), (state, detail) in self.helper_states.items():
            if of == sid:
                ask = self.helper_asks.get((sid, helper))
                helpers[helper] = {"state": state, "detail": detail, "for": ask}
        if helpers:
            # With the ask each is about: the portal takes it for that one only.
            out["helpers"] = helpers
        if session.get("model"):
            name = f"spark-s{sid}-model"
            model = containers.get(name)
            if model is None and sid in self.unsupported:
                out["model"] = "failed"
                out["detail"] = self.unsupported[sid][:300]
                return out
            if model is None:
                state = self.installer.state(session["model"])
                if state.get("state") in ("failed", "unsupported"):
                    out["model"] = "failed"
                    out["detail"] = (state.get("error") or "it could not be installed")[
                        :300
                    ]
                    return out
                out["model"] = "starting"
                if state:
                    out.update(install_report(state))
                return out
            if not model[1]:
                text = docker("logs", "--tail", "200", name)[1]
                if session["model"] not in self.plain and fast_load_failed(text):
                    self.problem("slow_load", last_words(text), text, session)
                    self.load_plainly(name, session["model"])
                    out["model"] = "starting"
                    return out
                out["model"] = "failed"
                out["detail"] = last_words("\n".join(text.splitlines()[-60:]))
                if name not in self.told:
                    self.told.add(name)
                    self.problem("model", out["detail"], text, session)
            elif self.http_ok(
                f"http://{self.address}:{int(session['model_port'])}/health"
            ):
                out["model"] = "ready"
                self.learn(name, session["model"])
            else:
                out["model"] = "starting"
                text = docker("logs", "--tail", "300", name)[1]
                out["detail"] = last_words("\n".join(text.splitlines()[-5:]))
                out.update(
                    self.progress(
                        name, session["model"], text, session.get("expected_start")
                    )
                )
        return out

    def elapsed(self, name):
        """Seconds since the container started (None if docker does not say)."""
        if name not in self.started_at:
            code, text = docker("inspect", "-f", "{{.State.StartedAt}}", name)
            self.started_at[name] = parse_started(text) if code == 0 else None
        started = self.started_at[name]
        if started is None:
            return None
        return max((datetime.now(timezone.utc) - started).total_seconds(), 0.0)

    def progress(self, name, model, text, told=None):
        """The progress bar of a model starting: per cent and seconds left."""
        elapsed = self.elapsed(name)
        if elapsed is None:
            return {}
        expected = expected_start(model, self.timings, told=told)
        done, _step = startup_progress(text, elapsed, expected)
        done = max(done, self.shown.get(name, 0))
        self.shown[name] = done
        left = expected - elapsed
        return {"progress": done, "eta": int(left) if left > 0 else None}

    def load_plainly(self, name, model):
        """fastsafetensors could not read this model: remove its server (the
        next cycle starts it again) and load it the usual way from now on."""
        log(f"spark-sessions: {model} loads without fastsafetensors")
        self.plain.add(model)
        try:
            tmp = self.plain_file + ".new"
            with open(tmp, "w") as fh:
                json.dump(sorted(self.plain), fh)
            os.replace(tmp, self.plain_file)
        except OSError as e:
            log(f"spark-sessions: could not keep {self.plain_file} ({e})")
        docker("rm", "-f", name)
        self.started_at.pop(name, None)
        self.shown.pop(name, None)

    def learn(self, name, model):
        """Once a model is up, keep how long its start took: the next start's
        bar goes by it. A model is installed before its server starts, so a
        start never downloads: the first starts kept from older agents (what
        downloading and starting took) still go to the portal."""
        if name not in self.shown:
            return
        self.shown.pop(name, None)
        elapsed = self.elapsed(name)
        if elapsed is None or elapsed < 5:
            return
        self.timings[model] = round(elapsed)
        keep(self.timings_file, self.timings)

    # the loop

    def cycle(self, reports):
        try:
            self.wanted, desired = self.talk(reports)
            if desired is not None:
                self.desired = desired
            self.heard = True
        except Exception as e:  # keep what we had: the portal comes back
            log(f"spark-sessions: the portal did not answer ({type(e).__name__})")
        wanted = still_on(self.wanted, datetime.now(timezone.utc))
        containers = present()
        if not self.heard:
            return []
        self.guard()
        remove, start = plan(wanted, containers)
        by_name = {n: s for s in wanted for n in names_of(s)}
        here = cached_models(MODELS)
        # The sessions' models first, then the rest the portal wants here.
        self.installer.want(
            [s["model"] for s in wanted if s.get("model")], self.desired
        )
        ids = {int(s["id"]) for s in wanted}
        self.unsupported = {k: v for k, v in self.unsupported.items() if k in ids}
        for name in remove:
            self.remove(name)
        for name in start:
            session = by_name[name]
            if name.endswith("-model"):
                # A model is served once installed; one no runtime here can
                # serve, never.
                if int(session["id"]) in self.unsupported:
                    continue
                if not installed(session["model"], MODELS, here):
                    continue
            self.start(name, session)
        self.installer.tick(here)
        self.tidy(ids)
        self.split_big()
        containers = present()
        try:
            self.fit_memory(wanted, containers)
        except Exception as e:
            log(f"spark-sessions: memory check: {type(e).__name__}: {e}")
        try:
            self.watch_mining(wanted, containers)
        except Exception as e:  # a look that failed is no reason to stop
            log(f"spark-sessions: mining check: {type(e).__name__}: {e}")
        try:
            self.watch_gpu(wanted, containers)
        except Exception as e:
            log(f"spark-sessions: GPU check: {type(e).__name__}: {e}")
        try:
            self.tend_helpers(wanted, containers)
        except Exception as e:
            log(f"spark-sessions: helpers: {type(e).__name__}: {e}")
        return [self.report(s, containers) for s in wanted]

    def look_helper(self, helper, name):
        """(what ``helper`` said in lab ``name``, whether it runs)."""
        module = self.helpers[helper]
        _code, text = docker("exec", name, "sh", "-c", module.LOOK, timeout=20)
        lines = text.rstrip("\n").splitlines()
        running = bool(lines) and lines[-1] == RUNNING_MARK
        return "\n".join(lines[:-1] if running else lines), running

    def stop_helper(self, helper, name):
        module = self.helpers[helper]
        env = tuple(getattr(module, "ENV", ()))
        docker("exec", *env, name, "sh", "-c", module.STOP, timeout=40)

    def forget_helper(self, sid, helper):
        self.helper_asks.pop((sid, helper), None)
        self.helper_states.pop((sid, helper), None)

    def tend_helpers(self, wanted, containers):
        """Start, watch and stop the helpers in each running lab as the
        portal says: a new ask starts one anew, no ask stops it (one that
        runs from before this agent started too). One the portal asks for
        that this machine does not have is reported as failed."""
        for session in wanted:
            sid = int(session["id"])
            name = f"spark-s{sid}-lab"
            if not (containers.get(name) or (0, False))[1]:
                continue
            asked_all = session.get("helpers")
            asked_all = asked_all if isinstance(asked_all, dict) else {}
            for helper, asked in asked_all.items():
                if helper not in self.helpers and isinstance(asked, int):
                    self.helper_asks[(sid, helper)] = asked
                    self.helper_states[(sid, helper)] = (
                        "failed",
                        "this machine does not have it",
                    )
            for helper in self.helpers:
                try:
                    self.tend_helper(sid, name, helper, asked_all.get(helper))
                except Exception as e:
                    log(f"spark-sessions: helper {helper}: {type(e).__name__}: {e}")

    def tend_helper(self, sid, name, helper, asked):
        key = (sid, helper)
        first_look = key not in self.helper_looked
        self.helper_looked.add(key)
        if not isinstance(asked, int) or isinstance(asked, bool):
            if key in self.helper_asks or (
                first_look and self.look_helper(helper, name)[1]
            ):
                self.stop_helper(helper, name)
                log(f"spark-sessions: stopped {helper} in session {sid}")
            self.forget_helper(sid, helper)
            return
        said, running = self.look_helper(helper, name)
        if key not in self.helper_asks and running:
            self.helper_asks[key] = asked  # this agent started again
        if self.helper_asks.get(key) != asked:
            if running:
                self.stop_helper(helper, name)
            module = self.helpers[helper]
            env = tuple(getattr(module, "ENV", ()))
            code, out = docker(
                "exec", "-d", *env, name, "sh", "-c", module.start(sid), timeout=20
            )
            self.helper_asks[key] = asked
            if code == 0:
                log(f"spark-sessions: started {helper} in session {sid}")
                self.helper_states[key] = ("starting", "")
            else:
                words = out.strip()[-200:] or "docker exec failed"
                self.helper_states[key] = ("failed", words)
            return
        self.helper_states[key] = helper_state(self.helpers[helper], said, running)

    def fit_memory(self, wanted, containers):
        """Give each code lab the memory its booking has now (the portal
        may change it while the lab runs) and keep what it uses, in RAM
        and on the GPU, for its report. Lowering it below what the lab
        uses makes the kernel stop its biggest process, as when it goes
        over what was booked: the portal does not offer that."""
        memory = {}
        held = None
        for session in wanted:
            sid = int(session["id"])
            name = f"spark-s{sid}-lab"
            if session.get("mode") != "code" or not (containers.get(name) or (0, 0))[1]:
                continue
            code, text = docker(
                "inspect", "-f", "{{.Id}} {{.HostConfig.Memory}}", name, timeout=10
            )
            try:
                cid, limit = text.split()
                limit = int(limit)
            except ValueError:
                continue
            if code != 0:
                continue
            gb = lab_memory_gb(session)
            if limit and limit != gb * GIB:
                code, out = docker(
                    "update",
                    "--memory",
                    f"{gb}g",
                    "--memory-swap",
                    f"{2 * gb}g",
                    name,
                    timeout=30,
                )
                if code == 0:
                    log(f"spark-sessions: {name} has {gb} GB now (had {limit / GIB:g})")
                    limit = gb * GIB
                else:
                    log(
                        f"spark-sessions: could not give {name} {gb} GB: {out.strip()[-300:]}"
                    )
                    self.problem(
                        "agent", f"{name}: {gb} GB: {out.strip()[-200:]}", out, session
                    )
            if held is None:
                held = {}
                for pid, mib in gpu_memory(
                    nvidia_smi("--query-compute-apps=pid,used_memory")
                ).items():
                    owner = container_of(pid)
                    held[owner] = held.get(owner, 0) + mib
            used = cgroup_memory_used(cid)
            memory[sid] = {
                "memory_limit_mb": limit // 2**20,
                "gpu_memory_mb": held.get(cid, 0),
            }
            if used is not None:
                memory[sid]["memory_used_mb"] = used // 2**20
        self.memory = memory

    def watch_mining(self, wanted, containers):
        """Stop whatever mines in a lab and tell the admin who it was."""
        now = time.monotonic()
        if now - self.mining_checked < MINE_CHECK:
            return
        self.mining_checked = now
        for session in wanted:
            name = f"spark-s{int(session['id'])}-lab"
            if not (containers.get(name) or (0, False))[1]:
                continue
            code, top = docker("top", name, "-eo", "pid,args")
            if code != 0:
                continue
            miners = mining_processes(top)
            pids = [
                int(line.split()[0])
                for line in top.splitlines()[1:]
                if line.split() and line.split()[0].isdigit()
            ]
            pools = []
            if pids:
                for table in ("tcp", "tcp6"):
                    try:
                        with open(f"/proc/{pids[0]}/net/{table}") as fh:
                            pools += pool_connections(fh.read())
                    except OSError:
                        pass
            if not miners and not pools:
                continue
            guilty = {pid for pid, _ in miners}
            guilty |= socket_owners(pids, [inode for _, inode in pools])
            for pid in guilty:
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass
            commands = dict(miners)
            for line in top.splitlines()[1:]:
                pid, _, command = line.strip().partition(" ")
                if pid.isdigit() and int(pid) in guilty:
                    commands.setdefault(int(pid), command.strip())
            lines = [commands[p] for p in sorted(commands)] + [
                f"-> {address}" for address, _ in pools
            ]
            log(f"spark-sessions: mining in {name}: {'; '.join(lines)[:300]}")
            self.problem("mining", "; ".join(lines), "\n".join(lines), session)

    def watch_gpu(self, wanted, containers):
        """Tell the admin, once, when the GPU has run flat out for half an
        hour with no code session: who runs on it. Nothing is stopped."""
        now = time.monotonic()
        if now - self.gpu_checked < GPU_CHECK:
            return
        self.gpu_checked = now

        def running(name):
            return (containers.get(name) or (0, False))[1]

        coding = any(
            s.get("mode") == "code" and running(f"spark-s{int(s['id'])}-lab")
            for s in wanted
        )
        use = gpu_use(nvidia_smi("--query-gpu=utilization.gpu"))
        if coding or use is None or use < GPU_BUSY:
            self.busy_since = None
            self.busy_told = False
            return
        if self.busy_since is None:
            self.busy_since = now
        if self.busy_told or now - self.busy_since < GPU_BUSY_FOR:
            return
        self.busy_told = True
        _, ps = docker("ps", "--format", "{{.ID}}\t{{.Names}}")
        names = dict(line.split("\t", 1) for line in ps.splitlines() if "\t" in line)
        found = [
            who_runs(pid, names)
            for pid in gpu_processes(nvidia_smi("--query-compute-apps=pid"))
        ]
        users = sorted({user for user, _ in found})
        lines = [line for _, line in found]
        models = [
            s
            for s in wanted
            if s.get("model") and running(f"spark-s{int(s['id'])}-model")
        ]
        minutes = round((now - self.busy_since) / 60)
        summary = f"GPU at {use}% for {minutes} min with no code session" + (
            f"; users: {', '.join(users)}" if users else ""
        )
        log(f"spark-sessions: {summary}")
        self.problem(
            "gpu",
            summary,
            "\n".join(lines) or "nvidia-smi lists no process",
            models[0] if len(models) == 1 else None,
        )

    def split_big(self):
        """Every five minutes, while no model is starting, rewrite in pieces
        one downloaded model with weights files too big for fastsafetensors
        (a minute or two for 60 GB, in the background), and remove the
        pieces of models no longer in the cache."""
        if self.splitting and self.splitting.is_alive():
            return
        if self.shown or self.installer.busy() or time.monotonic() < self.next_split:
            return
        self.next_split = time.monotonic() + 300
        for path in stale_reshards(MODELS):
            shutil.rmtree(path, ignore_errors=True)
        todo = [m for m in to_reshard(MODELS) if m not in self.split_failed]
        if not todo:
            return
        name = todo[0]
        need = snapshot_gib(name, MODELS) * 2**30 + 50 * 2**30
        if shutil.disk_usage(MODELS).free < need:
            self.split_failed.add(name)
            log(f"spark-sessions: no room to rewrite {name} in pieces")
            self.problem(
                "reshard",
                f"no room: {need / 2**30:.0f} GB needed, "
                f"{shutil.disk_usage(MODELS).free / 2**30:.0f} GB free",
                model=name,
            )
            return
        self.splitting = threading.Thread(
            target=self.split_one, args=(name,), daemon=True
        )
        self.splitting.start()

    def split_one(self, name):
        repo, _quant, revision = split_name(name)
        snap = snapshot_dir(repo, revision, MODELS)
        out = os.path.join(
            MODELS, RESHARDED, repo.replace("/", "--"), os.path.basename(snap)
        )
        began = time.monotonic()
        try:
            reshard(snap, out)
            log(
                f"spark-sessions: {name} rewritten in pieces in {time.monotonic() - began:.0f}s"
            )
        except Exception as e:
            self.split_failed.add(name)
            shutil.rmtree(out + ".partial", ignore_errors=True)
            log(f"spark-sessions: could not rewrite {name} in pieces ({e})")
            self.problem(
                "reshard",
                f"{type(e).__name__}: {e}",
                traceback.format_exc(),
                model=name,
            )

    def run(self):
        if (
            self.node < 1
            or not self.token
            or not self.address
            or "/sessions/api/node/" not in self.url
        ):
            log(
                "spark-sessions: set SPARK_AGENT_NODE, SPARK_AGENT_URL, SPARK_AGENT_TOKEN and SPARK_SESSIONS_ADDRESS"
            )
            return 2
        os.makedirs(ROOT, mode=0o711, exist_ok=True)
        log(
            f"spark-sessions {VERSION}: node {self.node} -> {self.url} every {self.interval:g}s, on {self.address}"
        )
        try:
            self.serve_peers()
        except OSError as e:
            log(f"spark-sessions: cannot serve models on {self.link} ({e})")
            self.problem("agent", f"cannot serve models to the other machines: {e}")
        reports = []
        while True:
            started = time.monotonic()
            try:
                self.probe()
                reports = self.cycle(reports)
            except Exception as e:  # keep going whatever happens
                log(f"spark-sessions: {type(e).__name__}: {e}")
                self.problem(
                    "agent", f"{type(e).__name__}: {e}", traceback.format_exc()
                )
            time.sleep(max(self.interval - (time.monotonic() - started), 1.0))


def owner_task(argv):
    """What the agent runs as the owner: ``save <home> <dst> <max> <max file>
    <owner json>``."""
    if argv[0] == "save":
        home, dst, max_bytes, max_file, owner = argv[1:6]
        max_bytes, max_file = int(max_bytes), int(max_file)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        _kept, skipped = pack_home(home, dst, max_bytes, max_file)
        with open(os.path.join(dst, "README.txt"), "w", encoding="utf-8") as fh:
            fh.write(
                saved_note(
                    json.loads(owner), skipped, max_file / 2**30, max_bytes / 2**30
                )
            )
        return 0
    return 2


if __name__ == "__main__":
    if len(sys.argv) > 1:
        sys.exit(owner_task(sys.argv[1:]))
    sys.exit(Agent(os.environ).run())
