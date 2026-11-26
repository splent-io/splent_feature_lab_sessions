#!/usr/bin/env python3
"""spark-sessions: runs on a machine what the portal says its bookings need.

Standard library only, so it is copied as it is to each machine (it runs as
root: it drives Docker). Every SPARK_SESSIONS_INTERVAL seconds (default 10)
it posts to the portal how each session is doing and gets back the sessions
that should be running on this machine. For each one it keeps two
containers, labelled ``spark.session=<id>``:

* ``spark-s<id>-model``: the booked model's server (model bookings only),
  with the booking's API key and the shared model cache
  /var/lib/spark-models: vLLM, with a share of the GPU memory matching the
  booking, for ``org/model`` and ``org/model@branch``; llama.cpp's
  llama-server for GGUF quantisations, ``org/repo-GGUF:QUANT``. Both
  answer the same OpenAI API on the same port.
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
SPARK_SESSIONS_MAX_MODEL_LEN, the images (SPARK_SESSIONS_VLLM_IMAGE,
SPARK_SESSIONS_VLLM_NEXT_IMAGE for the models the first cannot serve yet,
SPARK_SESSIONS_LLAMA_IMAGE, SPARK_SESSIONS_LAB_IMAGE), SPARK_SESSIONS_TZ, default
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
import urllib.request
from datetime import datetime, timezone

VERSION = "1.19.0"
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


#: A booked model: ``org/model``, ``org/model@branch`` or
#: ``org/repo-GGUF:QUANT`` (the portal checks it before it gets here).
NAME = re.compile(
    r"^(?P<repo>[A-Za-z0-9][\w.-]{0,95}/[\w.-]{1,95})"
    r"(?::(?P<quant>[\w.-]{1,60})|@(?P<revision>[\w.-]{1,100}))?$"
)
SPLIT = re.compile(r"-(\d{5})-of-(\d{5})$", re.I)
QUANT_AT_END = re.compile(r"(?:UD-)?(?:I?Q\d\w*|TQ\d\w*|MXFP4\w*|BF16|F16|F32)$", re.I)
WEIGHTS = (".safetensors", ".bin", ".pt")


def split_name(name):
    """(repo, GGUF quantisation, branch) of a booked model; the last two
    empty when it has none."""
    m = NAME.match(name or "")
    if not m:
        return name or "", "", ""
    return m["repo"], m["quant"] or "", m["revision"] or ""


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


def gguf_tag(path, repo):
    """The quantisation a GGUF file of ``repo`` belongs to, as
    ``llama-server -hf repo:TAG`` names it; None for what is not a model
    file. The portal works it out the same way."""
    file = path.replace(os.sep, "/").rsplit("/", 1)[-1]
    if not file.lower().endswith(".gguf") or "mmproj" in file.lower():
        return None
    stem = SPLIT.sub("", file[:-5])
    base = re.sub(r"[-_.]gguf$", "", repo.split("/", 1)[-1], flags=re.I)
    if stem.lower().startswith(base.lower() + "-") and len(stem) > len(base) + 1:
        return stem[len(base) + 1 :]
    found = QUANT_AT_END.search(stem)
    if found:
        return found.group(0)
    path = path.replace(os.sep, "/")
    return path.rsplit("/", 2)[-2] if "/" in path else stem


def gguf_files(folder, repo):
    """{tag: [its files]} of the GGUF quantisations whose files are all
    there (every part of a split one)."""
    groups, parts = {}, {}
    for rel in files_in(folder):
        tag = gguf_tag(rel, repo)
        if not tag:
            continue
        groups.setdefault(tag, []).append(rel)
        split = SPLIT.search(rel[:-5])
        parts[tag] = int(split.group(2)) if split else 1
    return {
        tag: files
        for tag, files in groups.items()
        if len(files) >= parts[tag]
        and all(os.path.exists(os.path.join(folder, f)) for f in files)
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


def serve_options(name, root=MODELS):
    """Extra ``vllm serve`` options a downloaded model needs.

    Embedding models (sentence-transformers ones bring modules.json) are
    served by the pooling runner: they answer /v1/embeddings, not chats.
    Mistral's own releases bring their tokenizer as tekken.json, which vLLM
    only reads in mistral mode; their image processor fails on start, so
    those serve text only."""
    repo, _quant, revision = split_name(name)
    snap = snapshot_dir(repo, revision, root)
    try:
        files = set(os.listdir(snap)) if snap else set()
    except OSError:
        return []
    if "modules.json" in files:
        return ["--runner", "pooling"]
    if "tekken.json" not in files:
        return []
    options = ["--tokenizer-mode", "mistral"]
    if "processor_config.json" in files:
        options += ["--limit-mm-per-prompt", '{"image": 0}']
    return options


#: Models the machine's vLLM image cannot serve yet, by the model_type of
#: their config.json, and the options each needs: they go to the newer
#: SPARK_SESSIONS_VLLM_NEXT_IMAGE. Inkling 2 (Thinking Machines, November
#: 2026) needs vLLM 0.35, not released yet: vLLM 26.09 stops at its first
#: step ("1 validation error for ModelConfig"). Its thinking comes back as
#: reasoning_content and it calls tools, as the vLLM recipe for it serves it.
INKLING = [
    "--reasoning-parser",
    "inkling",
    "--tool-call-parser",
    "inkling",
    "--enable-auto-tool-choice",
]
NEXT_VLLM = {"inkling2": INKLING, "inkling2_loop": INKLING, "inkling2_model": INKLING}
HUB = "https://huggingface.co"


def config_model_type(name, root=MODELS):
    """The model_type in a downloaded model's config.json ("" when there is
    none to read)."""
    repo, quant, revision = split_name(name)
    snap = snapshot_dir(repo, revision, root)
    if quant or not snap:
        return ""
    try:
        with open(os.path.join(snap, "config.json")) as fh:
            return str(json.load(fh).get("model_type") or "")
    except (OSError, ValueError, AttributeError):
        return ""


def hub_model_type(name, token="", timeout=5):
    """The model_type in the config.json of a model not downloaded yet, as
    the Hugging Face Hub has it ("" when it cannot be read)."""
    repo, quant, revision = split_name(name)
    if quant:
        return ""
    req = urllib.request.Request(
        f"{HUB}/{repo}/resolve/{revision or 'main'}/config.json",
        headers={"Authorization": f"Bearer {token}"} if token else {},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as res:
            return str(json.loads(res.read(2**20)).get("model_type") or "")
    except (urllib.error.URLError, OSError, ValueError, AttributeError):
        return ""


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


def model_command(session, max_len, root=MODELS, fast=True, model_type=None):
    """(which image, the arguments after it) of a session's model server.

    GGUF goes to llama-server (the image's entrypoint), which downloads into
    the same Hugging Face cache and takes the key from LLAMA_API_KEY; every
    layer on the GPU, the template of the model (--jinja) so that thinking
    comes back as reasoning_content, as vLLM's does. The rest goes to
    vLLM, on the branch booked when there is one. On the GB10's shared
    memory vLLM's usual loader copies the weights at about 140 MB/s (a
    minute and a half for 14 GiB): they are read with fastsafetensors (a
    couple of seconds) when the model is here with files of a sensible
    size, or rewritten in pieces of one, and ``fast`` is on; else read
    ahead into the page cache first. A model whose ``model_type`` (its
    config.json's, read here when not given) is in NEXT_VLLM goes to the
    newer vLLM ("vllm-next"), with the options it needs."""
    name = session["model"]
    repo, quant, revision = split_name(name)
    if quant:
        args = [
            "-hf",
            f"{repo}:{quant}",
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
        if "embed" in name.lower():
            args.append("--embeddings")
        return "llama", args
    shard = largest_shard_gib(name, root)
    pieces = (
        resharded_dir(name, root) if fast and (shard or 0) > BIG_SHARD_GIB else None
    )
    args = [
        "vllm",
        "serve",
        "/root/.cache/huggingface/" + os.path.relpath(pieces, root) if pieces else repo,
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
    args += serve_options(name, root)
    if model_type is None:
        model_type = config_model_type(name, root)
    if model_type in NEXT_VLLM:
        return "vllm-next", args + NEXT_VLLM[model_type]
    return "vllm", args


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
        self.vllm_image = env.get(
            "SPARK_SESSIONS_VLLM_IMAGE", "nvcr.io/nvidia/vllm:26.09-py3"
        )
        #: For the models the usual one cannot serve yet (NEXT_VLLM).
        self.vllm_next_image = env.get(
            "SPARK_SESSIONS_VLLM_NEXT_IMAGE", "vllm/vllm-openai:nightly"
        )
        #: The model_type of models not downloaded yet, as the Hub said.
        self.hub_types = {}
        self.llama_image = env.get(
            "SPARK_SESSIONS_LLAMA_IMAGE", "ghcr.io/ggml-org/llama.cpp:server-cuda"
        )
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
        #: Models starting: when each container started, the most shown of
        #: its progress (it never goes back) and whether it downloaded.
        self.started_at = {}
        self.shown = {}
        self.downloading = set()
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
            payload["images"] = {
                "lab": self.lab_image,
                "vllm": self.vllm_image,
                "vllm_next": self.vllm_next_image,
                "llama": self.llama_image,
            }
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
            answer = json.loads(res.read() or b"{}").get("sessions") or []
        with self.lock:
            self.saved = [s for s in self.saved if s not in saved]
            self.problems = [p for p in self.problems if p not in problems]
        return answer

    # containers

    def folder(self, session):
        return os.path.join(ROOT, str(int(session["id"])))

    def model_type(self, model):
        """The model_type of a booked model: from its config.json when it is
        downloaded, else from the Hub (asked once per model); "" for GGUF
        and when neither says."""
        if split_name(model)[1]:
            return ""
        found = config_model_type(model, MODELS)
        if found:
            return found
        if model not in self.hub_types:
            found = hub_model_type(model, self.hf_token)
            if not found:
                return ""
            self.hub_types[model] = found
        return self.hub_types[model]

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
            kind, command = model_command(
                session,
                self.max_len,
                MODELS,
                fast=model not in self.plain,
                model_type=self.model_type(model),
            )
            secrets = {"HF_TOKEN": self.hf_token, "TZ": self.tz}
            mounts = ["-v", f"{MODELS}:/root/.cache/huggingface"]
            if kind == "llama":
                # The image's CUDA compiles its kernels for the GB10 on the
                # first request (half a minute); kept on the shared disk, the
                # next servers find them done.
                secrets.update(
                    LLAMA_API_KEY=session["api_key"],
                    HF_HOME="/root/.cache/huggingface",
                    CUDA_CACHE_PATH="/root/.cache/huggingface/cuda-cache",
                    CUDA_CACHE_MAXSIZE="4294967296",
                )
            else:
                secrets["VLLM_API_KEY"] = session["api_key"]
                # The newer vLLM builds with other versions of everything:
                # its own cache.
                cache = "compile-cache" + ("/next" if kind == "vllm-next" else "")
                for folder_name, inside in COMPILE_CACHES:
                    mounts += ["-v", f"{MODELS}/{cache}/{folder_name}:{inside}"]
            # Downloaded already: no asking the Hub about every file (and no
            # waiting on it when it is slow or down).
            if model in cached_models(MODELS):
                secrets[
                    "LLAMA_ARG_OFFLINE" if kind == "llama" else "HF_HUB_OFFLINE"
                ] = "1"
            write_env(env_file, secrets)
            image = {"llama": self.llama_image, "vllm-next": self.vllm_next_image}.get(
                kind, self.vllm_image
            )
            # vLLM's own images begin with ``vllm serve`` (their entrypoint);
            # NVIDIA's run the command given.
            entry = ["--entrypoint", command[0]] if kind == "vllm-next" else []
            if entry:
                command = command[1:]
            args = (
                common
                + [
                    "--device",
                    "nvidia.com/gpu=all",
                    "--ipc=host",
                    "--env-file",
                    env_file,
                ]
                + mounts
                + entry
                + [
                    "-p",
                    f"{self.address}:{int(session['model_port'])}:8000",
                    image,
                ]
                + command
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
        self.downloading.discard(name)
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
            if model and not model[1]:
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
            elif model and self.http_ok(
                f"http://{self.address}:{int(session['model_port'])}/health"
            ):
                out["model"] = "ready"
                self.learn(name, session["model"])
            else:
                out["model"] = "starting"
                if model:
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
        if name not in self.shown and snapshot_gib(model) == 0:
            # Not on the disk when it began: this start downloads it.
            self.downloading.add(name)
        expected = expected_start(model, self.timings, told=told)
        done, step = startup_progress(text, elapsed, expected)
        if step == "download":
            self.downloading.add(name)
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
        bar goes by it. A start that downloaded the model first is kept
        apart, with the size downloaded: what a first start takes."""
        if name not in self.shown:
            return
        self.shown.pop(name, None)
        elapsed = self.elapsed(name)
        downloaded = name in self.downloading
        self.downloading.discard(name)
        if elapsed is None or elapsed < 5:
            return
        if downloaded:
            self.firsts[model] = [round(elapsed), round(snapshot_gib(model), 1)]
            keep(self.firsts_file, self.firsts)
        else:
            self.timings[model] = round(elapsed)
            keep(self.timings_file, self.timings)

    # the loop

    def cycle(self, reports):
        try:
            self.wanted = self.talk(reports)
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
        for name in remove:
            self.remove(name)
        for name in start:
            self.start(name, by_name[name])
        self.tidy({int(s["id"]) for s in wanted})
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
        if self.shown or time.monotonic() < self.next_split:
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
        reports = []
        while True:
            started = time.monotonic()
            try:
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
