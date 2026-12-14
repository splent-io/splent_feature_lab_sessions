"""The machine agent's decisions, without docker or a network."""

import json
import importlib.util
import os
import tarfile
import time
from pathlib import Path

import pytest

AGENT = Path(__file__).resolve().parents[2] / "agent" / "spark_sessions.py"


@pytest.fixture(scope="module")
def agent():
    spec = importlib.util.spec_from_file_location("spark_sessions", AGENT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(autouse=True)
def _no_firewall(request, monkeypatch):
    """No test touches the real network or firewall: the labs' guard is
    taken as in place unless a test says otherwise, and the Hub knows no
    model."""
    if "agent" in request.fixturenames:
        module = request.getfixturevalue("agent")
        monkeypatch.setattr(module, "guard_labs", lambda address: "")
        monkeypatch.setattr(module, "iptables", lambda *a: (1, "no iptables"))

        def no_hub(*a, **k):
            raise OSError("no Hub in the tests")

        monkeypatch.setattr(module.modelspec, "facts_on_hub", no_hub)


def _session(**extra):
    base = {
        "id": 7,
        "mode": "model",
        "model": "Qwen/Qwen3-8B",
        "user": "ana",
        "uid": None,
        "model_port": 30007,
        "console_port": 45007,
        "api_key": "sk-spark-7-x",
        "console_token": "t",
        "memory_gb": 40,
        "gpu_share": 0.3,
        "until": "2099-01-01T00:00:00Z",
    }
    base.update(extra)
    return base


def test_the_sessions_url_comes_from_the_telemetry_one(agent):
    assert (
        agent.sessions_url("https://p.example/machines/api/telemetry", 2)
        == "https://p.example/sessions/api/node/2"
    )


def test_containers_by_session(agent):
    assert agent.names_of(_session()) == ["spark-s7-lab", "spark-s7-model"]
    assert agent.names_of(_session(model=None, mode="code")) == ["spark-s7-lab"]


def test_parse_ps(agent):
    out = "spark-s7-lab\t7\trunning\nspark-s7-model\t7\texited\nother\t\trunning\n"
    present = agent.parse_ps(out)
    assert present["spark-s7-lab"] == (7, True)
    assert present["spark-s7-model"] == (7, False)
    assert "other" not in present


def test_plan_starts_what_is_missing_and_removes_what_is_over(agent):
    present = {"spark-s3-lab": (3, True), "spark-s7-lab": (7, True)}
    remove, start = agent.plan([_session()], present)
    assert remove == ["spark-s3-lab"]
    assert start == ["spark-s7-model"]


def test_a_stopped_model_is_left_for_the_report(agent):
    present = {"spark-s7-lab": (7, True), "spark-s7-model": (7, False)}
    remove, start = agent.plan([_session()], present)
    assert remove == [] and start == []


def test_a_stopped_console_is_started_again(agent):
    present = {"spark-s7-lab": (7, False), "spark-s7-model": (7, True)}
    remove, start = agent.plan([_session()], present)
    assert remove == ["spark-s7-lab"] and start == ["spark-s7-lab"]


def test_until(agent):
    from datetime import datetime, timezone

    now = datetime(2026, 11, 13, tzinfo=timezone.utc)
    over = _session(id=8, until="2000-01-01T00:00:00Z")
    assert [s["id"] for s in agent.still_on([_session(), over], now)] == [7]


def test_nothing_is_removed_before_the_portal_answers(agent, monkeypatch):
    bot = agent.Agent(
        {
            "SPARK_AGENT_NODE": "1",
            "SPARK_AGENT_TOKEN": "t",
            "SPARK_AGENT_URL": "http://p/machines/api/telemetry",
            "SPARK_SESSIONS_ADDRESS": "10.0.0.1",
        }
    )
    removed = []

    def down(reports):
        raise OSError("portal down")

    monkeypatch.setattr(bot, "talk", down)
    monkeypatch.setattr(agent, "present", lambda: {"spark-s3-lab": (3, True)})
    monkeypatch.setattr(bot, "remove", removed.append)
    monkeypatch.setattr(bot, "tidy", lambda ids: removed.append(ids))
    assert bot.cycle([]) == []
    assert removed == []


def test_the_last_words_of_a_log(agent):
    assert agent.last_words("a\n\nERROR boom\n") == "ERROR boom"
    assert len(agent.last_words("x" * 1000)) <= 300


def test_the_console_runs_under_its_booking(agent):
    script = agent.lab_script(_session())
    assert "--ServerApp.base_url=/console/7/" in script
    assert "/lab/storage" in script


def test_the_read_only_models_do_not_look_like_a_folder_to_save_in(agent):
    script = agent.lab_script(_session())
    assert '"$HOME/models-readonly"' in script
    assert 'rm -f "$HOME/models"' in script


def test_a_first_pip_install_is_seen_without_restarting_the_kernel(agent):
    script = agent.lab_script(_session())
    made = script.index("site.getusersitepackages()")
    assert "mkdir -p" in script and made < script.index("exec jupyter lab")


def test_the_welcome_notebook_is_in_english(agent):
    text = str(agent.welcome_notebook(_session()))
    assert "Your Spark session" in text and "models-readonly/" in text


def test_the_welcome_notebook_fits_the_booking(agent):
    model = agent.welcome_notebook(_session())
    code = agent.welcome_notebook(_session(mode="code", model=None))
    assert "openai" in str(model) and "Qwen/Qwen3-8B" in str(model)
    assert "torch" in str(code)


def test_a_code_session_is_told_which_models_are_here_and_how_to_load_one(agent):
    models = [
        ("acme/big", 60.0, ""),
        ("acme/small", 5.7, ""),
        ("acme/tiny-embed", 1.1, "embedding"),
        ("acme/Next-GGUF:Q4", 2.0, "GGUF"),
        ("acme/small@v2", 3.0, ""),
    ]
    nb = agent.welcome_notebook(_session(mode="code", model=None, memory_gb=16), models)
    text = "".join(c["source"] for c in nb["cells"] if c["cell_type"] == "markdown")
    code = [c["source"] for c in nb["cells"] if c["cell_type"] == "code"]
    assert "**16 GB**" in text
    assert (
        "| `acme/big` | 60 |" in text and "| `acme/Next-GGUF:Q4` | 2 | GGUF |" in text
    )
    assert "~/.cache" in text  # what is downloaded is not kept
    assert code[1] == "%pip install -q transformers accelerate"
    # The smallest chat model that fits: not the embedding, GGUF or branch.
    assert "name = 'acme/small'" in code[2] and "local_files_only=True" in code[2]
    # Nothing that fits: no example, still the list.
    none = agent.welcome_notebook(
        _session(mode="code", model=None, memory_gb=4), models[:1]
    )
    assert len([c for c in none["cells"] if c["cell_type"] == "code"]) == 1
    assert "acme/big" in str(none)


def test_local_models_name_their_kind_and_size(agent, tmp_path):
    _snapshot(tmp_path, "acme/chat", ["model.safetensors"])
    _snapshot(tmp_path, "acme/embed", ["model.safetensors", "modules.json"])
    root = str(tmp_path)
    found = {name: (gib, kind) for name, gib, kind in agent.local_models(root)}
    assert found == {"acme/chat": (0.0, ""), "acme/embed": (0.0, "embedding")}


def test_the_hub_warning_is_not_worth_showing(agent):
    log = (
        "Downloading model.safetensors\n"
        "Warning: You are sending unauthenticated requests to the HF Hub. "
        "Please set a HF_TOKEN to enable higher rate limits and faster downloads.\n"
    )
    assert agent.last_words(log) == "Downloading model.safetensors"


def test_the_console_knows_the_person_by_name(agent):
    passwd, group = agent.identity_files("ana", 2001)
    assert "ana:x:2001:2001:ana:/home/ana:/bin/bash" in passwd
    assert passwd.startswith("root:x:0:0:")
    assert "ana:x:2001:" in group


def test_the_console_does_not_fetch_news(agent):
    (settings,) = agent.LAB_SETTINGS.values()
    assert settings["fetchNews"] == "false" and settings["checkForUpdates"] is False


def test_only_complete_downloads_count_as_cached(agent, tmp_path):
    hub = tmp_path / "hub"
    done = hub / "models--openai--gpt-oss-20b"
    (done / "snapshots" / "abc").mkdir(parents=True)
    (done / "snapshots" / "abc" / "model.safetensors").write_text("")
    (done / "blobs").mkdir()
    (done / "blobs" / "x").write_text("")
    half = hub / "models--Qwen--Qwen3-8B"
    (half / "snapshots" / "def").mkdir(parents=True)
    (half / "blobs").mkdir()
    (half / "blobs" / "y.incomplete").write_text("")
    (hub / "models--google--gemma-3-27b-it" / "blobs").mkdir(parents=True)
    (hub / ".locks").mkdir()
    (hub / "datasets--a--b" / "snapshots" / "1").mkdir(parents=True)
    assert agent.cached_models(str(tmp_path)) == ["openai/gpt-oss-20b"]
    assert agent.cached_models(str(tmp_path / "missing")) == []


def _unpacked(dst, into):
    with tarfile.open(dst / "home.tar") as tar:
        tar.extractall(into, filter="tar")
    return into


def test_the_home_is_kept_without_caches_links_or_big_files(agent, tmp_path):
    home, dst = tmp_path / "home", tmp_path / "kept"
    (home / "work" / "empty").mkdir(parents=True)
    (home / "work" / "notes.ipynb").write_text("{}")
    (home / "work" / "big.bin").write_bytes(b"x" * 300)
    (home / ".cache" / "pip").mkdir(parents=True)
    (home / ".cache" / "pip" / "wheel").write_text("w")
    (home / "work" / ".ipynb_checkpoints").mkdir()
    (home / "storage").symlink_to("/lab/storage")
    (home / "models-readonly").symlink_to("/lab/models")
    (home / "work" / "link").symlink_to("notes.ipynb")
    kept, skipped = agent.pack_home(str(home), str(dst), 10_000, 200)
    assert sorted(p.name for p in dst.iterdir()) == ["home.tar"]
    out = _unpacked(dst, tmp_path / "out")
    assert (out / "work" / "notes.ipynb").read_text() == "{}"
    assert (out / "work" / "link").is_symlink()
    assert (out / "work" / "empty").is_dir()
    assert not (out / ".cache").exists()
    assert not (out / "work" / ".ipynb_checkpoints").exists()
    assert not (out / "storage").exists() and not (out / "models-readonly").exists()
    assert skipped == ["work/big.bin"] and kept == 2


def test_what_goes_past_the_cap_is_listed(agent, tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    for name in ("a", "b", "c"):
        (home / name).write_bytes(b"x" * 100)
    kept, skipped = agent.pack_home(str(home), str(tmp_path / "kept"), 250, 1000)
    assert kept == 200 and skipped == ["c"]
    note = agent.saved_note({"id": 4, "what": "JupyterLab"}, skipped, 2, 10)
    assert "session 4" in note and "  c" in note and "tar -xf home.tar" in note


def test_a_file_that_cannot_be_opened_is_listed(agent, tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    for name in ("a", "b"):
        (home / name).write_bytes(b"x" * 100)
    real = open

    def locked(path, *a, **k):
        if str(path).endswith("/b"):
            raise PermissionError(13, "Permission denied")
        return real(path, *a, **k)

    monkeypatch.setattr("builtins.open", locked)
    kept, skipped = agent.pack_home(str(home), str(tmp_path / "kept"), 10_000, 1000)
    monkeypatch.undo()
    assert kept == 100 and skipped == ["b"]
    assert [
        p.name for p in _unpacked(tmp_path / "kept", tmp_path / "out").iterdir()
    ] == ["a"]


def test_the_archive_is_there_only_when_it_is_whole(agent, tmp_path, monkeypatch):
    home, dst = tmp_path / "home", tmp_path / "kept"
    home.mkdir()
    for name in ("a", "b"):
        (home / name).write_bytes(b"x" * 100)
    real = agent.tarfile.TarFile.addfile
    seen = []

    def broken(self, info, fileobj=None):
        seen.append(info.name)
        assert (dst / "home.tar.part").exists() and not (dst / "home.tar").exists()
        if info.name == "b":
            raise OSError(5, "Input/output error")
        return real(self, info, fileobj)

    monkeypatch.setattr(agent.tarfile.TarFile, "addfile", broken)
    with pytest.raises(OSError):
        agent.pack_home(str(home), str(dst), 10_000, 1000)
    assert "b" in seen and list(dst.iterdir()) == []


def test_the_trash_is_not_kept(agent, tmp_path):
    home, dst = tmp_path / "home", tmp_path / "kept"
    (home / ".local" / "share" / "Trash" / "files").mkdir(parents=True)
    (home / ".local" / "share" / "Trash" / "files" / "old.ipynb").write_text("{}")
    (home / ".local" / "lib").mkdir(parents=True)
    (home / ".local" / "lib" / "pkg.py").write_text("x")
    (home / "work" / "Trash").mkdir(parents=True)
    (home / "work" / "Trash" / "mine.txt").write_text("x")
    kept, skipped = agent.pack_home(str(home), str(dst), 10_000, 1000)
    out = _unpacked(dst, tmp_path / "out")
    assert not (out / ".local" / "share" / "Trash").exists()
    assert (out / ".local" / "lib" / "pkg.py").exists()
    assert (out / "work" / "Trash" / "mine.txt").exists()
    assert skipped == []


def _environment(folder, files, size, conda=False):
    folder.mkdir(parents=True)
    if conda:
        (folder / "conda-meta").mkdir()
    else:
        (folder / "pyvenv.cfg").write_text("home = /usr/bin")
    (folder / "lib").mkdir()
    for i in range(files):
        (folder / "lib" / f"m{i}.py").write_bytes(b"x" * size)


def test_the_work_goes_in_before_a_python_environment(agent, tmp_path):
    home = tmp_path / "home"
    _environment(home / "proj" / "a_venv", 5, 100)
    (home / "proj" / "z_results.csv").write_bytes(b"r" * 300)
    # Room for the work and not for the environment, which sorts first.
    kept, skipped = agent.pack_home(str(home), str(tmp_path / "kept"), 500, 1000)
    out = _unpacked(tmp_path / "kept", tmp_path / "out")
    assert (out / "proj" / "z_results.csv").read_bytes() == b"r" * 300
    assert not (out / "proj" / "a_venv").exists()
    assert kept == 300
    assert skipped == ["proj/a_venv/ (a Python environment: install it again)"]


def test_a_python_environment_with_room_is_kept_whole(agent, tmp_path):
    home = tmp_path / "home"
    _environment(home / "venv", 5, 100)
    _environment(home / "envs" / "data", 2, 10, conda=True)
    (home / "notes.ipynb").write_text("{}")
    kept, skipped = agent.pack_home(str(home), str(tmp_path / "kept"), 10_000, 1000)
    out = _unpacked(tmp_path / "kept", tmp_path / "out")
    assert sorted(p.name for p in (out / "venv" / "lib").iterdir()) == [
        f"m{i}.py" for i in range(5)
    ]
    assert (out / "venv" / "pyvenv.cfg").exists()
    assert (out / "envs" / "data" / "conda-meta").is_dir()
    assert skipped == []


def test_a_python_environment_with_a_file_too_big_is_left_out_whole(agent, tmp_path):
    home = tmp_path / "home"
    _environment(home / "venv", 3, 100)
    (home / "venv" / "lib" / "huge.so").write_bytes(b"x" * 2000)
    kept, skipped = agent.pack_home(str(home), str(tmp_path / "kept"), 10_000, 1000)
    out = _unpacked(tmp_path / "kept", tmp_path / "out")
    assert not (out / "venv").exists() and kept == 0
    assert skipped == ["venv/ (a Python environment: install it again)"]


def test_a_continued_session_brings_back_its_files_once(agent):
    script = agent.lab_script(_session(restore="session-4"))
    assert (
        'tar -xf "/lab/storage/past-sessions/session-4/home.tar" -C "$HOME"' in script
    )
    # A session kept as a folder, before the archive, is still copied.
    assert "/lab/storage/past-sessions/session-4/." in script
    assert ".spark-restored" in script
    assert script.index("tar -xf") < script.index("jupyter lab")
    # Only a well-formed name reaches the shell.
    for script in (
        agent.lab_script(_session(restore="x; rm -rf /")),
        agent.lab_script(_session()),
    ):
        assert "tar -xf" not in script and "cp -a" not in script


def _started(agent, monkeypatch, tmp_path, name, env=None):
    """Start ``name`` with docker faked; returns its env file as a dict."""
    monkeypatch.setattr(agent, "ROOT", str(tmp_path))
    monkeypatch.setattr(agent, "STORAGE", str(tmp_path / "warehouse"))
    monkeypatch.setattr(agent, "MODELS", str(tmp_path / "models"))
    monkeypatch.setattr(agent.os, "chown", lambda *a: None)
    monkeypatch.setattr(agent, "docker", lambda *a, **k: (0, ""))
    _install(tmp_path / "models", "Qwen/Qwen3-8B")
    bot = agent.Agent({"SPARK_SESSIONS_ADDRESS": "10.0.0.1", **(env or {})})
    bot.start(name, _session())
    which = "model.env" if name.endswith("-model") else "lab.env"
    lines = (tmp_path / "7" / which).read_text().splitlines()
    return dict(line.split("=", 1) for line in lines)


@pytest.mark.parametrize("name", ["spark-s7-lab", "spark-s7-model"])
def test_the_containers_tell_the_time_in_madrid(agent, monkeypatch, tmp_path, name):
    assert _started(agent, monkeypatch, tmp_path, name)["TZ"] == "Europe/Madrid"


def test_the_zone_can_be_changed(agent, monkeypatch, tmp_path):
    env = _started(
        agent, monkeypatch, tmp_path, "spark-s7-lab", {"SPARK_SESSIONS_TZ": "UTC"}
    )
    assert env["TZ"] == "UTC"


BOOT = "(APIServer pid=1) INFO 11-14 01:49:05 [model.py:684] Resolved architecture: Qwen2ForCausalLM\n"
WEIGHTS = (
    BOOT
    + "(EngineCore pid=332) INFO 11-14 01:49:18 [weight_utils.py:863] Checkpoint size: 14.19 GiB.\n"
    + "Loading safetensors checkpoint shards:   0% Completed | 0/1 [00:00<?, ?it/s]\r"
)
GRAPHS = (
    WEIGHTS
    + "\n(EngineCore pid=332) INFO 11-14 01:50:52 [monitor.py:53] torch.compile took 7.98 s in total\n"
    + "Capturing CUDA graphs (PIECEWISE):  33%|###  | 17/51 [00:37<02:51,  5.05s/it]\r"
)


def test_the_start_goes_by_the_step_the_log_is_in(agent):
    assert agent.startup_progress(BOOT, 0, 180) == (0, "boot")
    # A single shard says nothing: the time gone does, within the step.
    assert agent.startup_progress(WEIGHTS, 0, 180) == (8, "weights")
    assert agent.startup_progress(WEIGHTS, 54, 180) == (30, "weights")
    assert agent.startup_progress(WEIGHTS, 999, 180) == (60, "weights")
    # The graphs count themselves: 17 of 51 is a third of their step.
    assert agent.startup_progress(GRAPHS, 0, 180) == (79, "gpu")


def test_several_shards_count_themselves(agent):
    log = (
        BOOT
        + "Loading safetensors checkpoint shards:  50% Completed | 2/4 [00:10<00:10]\r"
    )
    assert agent.startup_progress(log, 0, 600) == (34, "weights")


def test_the_start_never_says_done(agent):
    log = (
        GRAPHS
        + "\n(APIServer pid=1) INFO Starting vLLM API server 0 on http://0.0.0.0:8000\n"
    )
    assert agent.startup_progress(log, 9999, 180) == (99, "api")


def test_a_start_is_expected_to_take_what_it_took_last_time(agent, tmp_path):
    snap = tmp_path / "hub" / "models--acme--m" / "snapshots" / "abc"
    snap.mkdir(parents=True)
    (snap / "model.safetensors").write_bytes(b"\0" * 2**20)
    assert agent.expected_start("acme/m", {}, str(tmp_path)) == pytest.approx(
        agent.GUESS_BASE + agent.GUESS_PER_GIB / 1024
    )
    assert agent.expected_start("acme/m", {"acme/m": 170}, str(tmp_path)) == 170
    assert agent.expected_start("acme/none", {}, str(tmp_path)) == agent.GUESS_BASE
    # Not started here yet: what the portal expects, download and all.
    assert agent.expected_start("acme/none", {}, str(tmp_path), told=600) == 600
    assert (
        agent.expected_start("acme/m", {"acme/m": 170}, str(tmp_path), told=600) == 170
    )
    assert (
        agent.expected_start("acme/none", {}, str(tmp_path), told=True)
        == agent.GUESS_BASE
    )


def test_a_start_is_kept_and_older_first_starts_still_go_to_the_portal(
    agent, monkeypatch, tmp_path
):
    from datetime import datetime, timedelta, timezone

    (tmp_path / "first-start-times.json").write_text(
        json.dumps({"acme/new": [610, 15.0]})
    )
    bot = _bot(agent, monkeypatch, tmp_path)
    began = datetime.now(timezone.utc) - timedelta(seconds=300)
    bot.started_at["spark-s2-model"] = began
    bot.progress("spark-s2-model", "acme/old", "", told=900)
    bot.learn("spark-s2-model", "acme/old")
    # A model is installed before its server starts: a start is a start.
    assert bot.timings == {"acme/old": 300}
    assert bot.firsts == {"acme/new": [610, 15.0]}


def test_docker_start_times(agent):
    assert agent.parse_started("2026-11-14T01:48:45.123456789Z\n").hour == 1
    assert agent.parse_started("0001-01-01T00:00:00Z") is None
    assert agent.parse_started("Error: No such object") is None


def test_the_rules_give_some_models_their_options(agent, monkeypatch, tmp_path):
    models = tmp_path / "models"
    _install(
        models,
        "mistralai/Ministral-3-8B-Instruct-2512",
        extra=("tekken.json", "processor_config.json"),
    )
    _install(models, "mistralai/Mistral-Small", extra=("tekken.json",))
    _install(models, "Qwen/Qwen3-Embedding-8B", extra=("modules.json",))
    args, _env = _command(
        agent, monkeypatch, tmp_path, "mistralai/Ministral-3-8B-Instruct-2512"
    )
    assert args[-4:] == [
        "--tokenizer-mode",
        "mistral",
        "--limit-mm-per-prompt",
        '{"image": 0}',
    ]
    args, _env = _command(agent, monkeypatch, tmp_path, "mistralai/Mistral-Small")
    assert args[-2:] == ["--tokenizer-mode", "mistral"]
    args, _env = _command(agent, monkeypatch, tmp_path, "Qwen/Qwen3-Embedding-8B")
    assert args[-2:] == ["--runner", "pooling"]
    args, _env = _command(agent, monkeypatch, tmp_path, "Qwen/Qwen3-8B")
    assert "--tokenizer-mode" not in args and "--runner" not in args


def test_a_rule_that_names_what_it_does_not_know_holds_for_no_model(agent):
    facts = {"name": "acme/m", "format": "safetensors", "has": ["config.json"]}
    rules = [
        {"family": "vllm", "when": {"filez": "config.json"}, "args": ["--x"]},
        {"family": "llama", "when": {}, "args": ["--y"]},
        {"when": {"format": "safetensors"}, "args": ["--z"]},
        {"when": {"format": "safetensors"}, "args": ["--z"]},
    ]
    runtime = {"name": "vllm", "family": "vllm"}
    assert agent.modelspec.extra_args(rules, runtime, facts) == ["--z"]


def _gguf(arch="qwen3", pre="qwen2", pooling=None):
    """The first bytes of a GGUF file whose header says ``arch``, ``pre``
    and, given, the pooling."""
    import struct

    def text(t):
        raw = t.encode()
        return struct.pack("<Q", len(raw)) + raw

    pairs = [
        text("general.architecture") + struct.pack("<I", 8) + text(arch),
        text("tokenizer.ggml.pre") + struct.pack("<I", 8) + text(pre),
    ]
    if pooling is not None:
        pairs.append(
            text(f"{arch}.pooling_type")
            + struct.pack("<I", 4)
            + struct.pack("<I", pooling)
        )
    return b"GGUF" + struct.pack("<IQQ", 3, 0, len(pairs)) + b"".join(pairs)


def _install(root, name, extra=(), config=None, gguf=None, commit="a"):
    """Put model ``name`` on a machine's disk at ``root`` as installed: a
    safetensors one with its config.json, a GGUF quantisation with its
    header (``gguf``: the bytes, by default a qwen3)."""
    from pathlib import Path

    root = Path(root)
    repo, quant, revision = name, "", "main"
    if "@" in repo:
        repo, revision = repo.split("@", 1)
    if ":" in repo:
        repo, quant = repo.split(":", 1)
    if quant:
        snap = _snapshot(root, repo, list(extra), commit, revision)
        snap.mkdir(parents=True, exist_ok=True)
        (snap / f"model-{quant}.gguf").write_bytes((gguf or _gguf()) + b"\0" * 64)
        return snap
    snap = _snapshot(root, repo, ["model.safetensors", *extra], commit, revision)
    (snap / "config.json").write_text(
        json.dumps(
            config or {"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3"}
        )
    )
    return snap


def _snapshot(tmp_path, repo, files, commit="a", ref="main"):
    base = tmp_path / "hub" / ("models--" + repo.replace("/", "--"))
    snap = base / "snapshots" / commit
    for f in files:
        (snap / f).parent.mkdir(parents=True, exist_ok=True)
        (snap / f).write_bytes(b"x" * 1024)
    (base / "refs").mkdir(parents=True, exist_ok=True)
    (base / "refs" / ref).write_text(commit)
    (base / "blobs").mkdir(exist_ok=True)
    return snap


def test_names_split_into_repo_quantisation_and_branch(agent):
    assert agent.split_name("Qwen/Qwen3-8B") == ("Qwen/Qwen3-8B", "", "")
    assert agent.split_name("acme/Next-GGUF:UD-IQ4_XS") == (
        "acme/Next-GGUF",
        "UD-IQ4_XS",
        "",
    )
    assert agent.split_name("acme/model@v2") == ("acme/model", "", "v2")


@pytest.mark.parametrize(
    "path, tag",
    [
        ("UD-IQ4_XS/Next-UD-IQ4_XS-00001-of-00003.gguf", "UD-IQ4_XS"),
        ("Next-Q4_K_M.gguf", "Q4_K_M"),
        ("model-q8_0.gguf", "q8_0"),
        ("BF16/whatever-00002-of-00002.gguf", "BF16"),
        ("mmproj-F16.gguf", None),
        ("config.json", None),
    ],
)
def test_gguf_files_are_named_by_their_quantisation(agent, path, tag):
    assert agent.gguf_tag(path, "acme/Next-GGUF") == tag


def test_gguf_quantisations_are_cached_when_all_their_parts_are(agent, tmp_path):
    _snapshot(
        tmp_path,
        "acme/Next-GGUF",
        [
            "Next-Q4_K_M.gguf",
            "UD-IQ4_XS/Next-UD-IQ4_XS-00001-of-00002.gguf",
            "UD-IQ4_XS/Next-UD-IQ4_XS-00002-of-00002.gguf",
            "Q8_0/Next-Q8_0-00001-of-00003.gguf",
            "mmproj-F16.gguf",
            "README.md",
        ],
    )
    assert agent.cached_models(str(tmp_path)) == [
        "acme/Next-GGUF:Q4_K_M",
        "acme/Next-GGUF:UD-IQ4_XS",
    ]
    assert agent.snapshot_gib("acme/Next-GGUF:UD-IQ4_XS", str(tmp_path)) == (
        2048 / 2**30
    )
    assert agent.snapshot_gib("acme/Next-GGUF:Q8_0", str(tmp_path)) == 0


def test_other_branches_are_cached_by_name(agent, tmp_path):
    _snapshot(tmp_path, "acme/model", ["model.safetensors"])
    _snapshot(
        tmp_path, "acme/model", ["model.safetensors", "more.safetensors"], "b", "v2"
    )
    root = str(tmp_path)
    assert agent.cached_models(root) == ["acme/model", "acme/model@v2"]
    assert agent.snapshot_gib("acme/model", root) == 1024 / 2**30
    assert agent.snapshot_gib("acme/model@v2", root) == 2048 / 2**30
    assert agent.snapshot_gib("acme/model@v3", root) == 0


def _command(agent, monkeypatch, tmp_path, model, caps=None, install=True):
    """The docker command that starts a model session, and its env file:
    the model installed first (unless it is there already, or ``install``
    is off), the runtimes able to serve what ``caps`` says."""
    seen = []
    models = tmp_path / "models"
    if install and not agent.snapshot_dir(
        agent.split_name(model)[0], agent.split_name(model)[2], str(models)
    ):
        _install(models, model)
    monkeypatch.setattr(agent, "ROOT", str(tmp_path))
    monkeypatch.setattr(agent, "STORAGE", str(tmp_path / "warehouse"))
    monkeypatch.setattr(agent, "MODELS", str(tmp_path / "models"))
    monkeypatch.setattr(agent.os, "chown", lambda *a: None)
    monkeypatch.setattr(agent, "docker", lambda *a, **k: seen.append(a) or (0, ""))
    bot = agent.Agent({"SPARK_SESSIONS_ADDRESS": "10.0.0.1"})
    bot.caps = dict(caps or {})
    bot.start("spark-s7-model", _session(model=model))
    run = next(list(call) for call in seen if call and call[0] == "run")
    lines = (tmp_path / "7" / "model.env").read_text().splitlines()
    return run, dict(line.split("=", 1) for line in lines)


def test_gguf_is_served_by_llama_cpp_from_the_disk(agent, monkeypatch, tmp_path):
    models = tmp_path / "models"
    snap = _snapshot(
        models,
        "acme/Next-GGUF",
        [
            "UD-IQ4_XS/Next-UD-IQ4_XS-00002-of-00002.gguf",
            "mmproj-BF16.gguf",
            "mmproj-F16.gguf",
        ],
    )
    (snap / "UD-IQ4_XS/Next-UD-IQ4_XS-00001-of-00002.gguf").write_bytes(_gguf())
    args, env = _command(agent, monkeypatch, tmp_path, "acme/Next-GGUF:UD-IQ4_XS")
    image = next(
        i for i, a in enumerate(args) if a.startswith("ghcr.io/ggml-org/llama.cpp:")
    )
    inside = "/root/.cache/huggingface/hub/models--acme--Next-GGUF/snapshots/a"
    assert args[image + 1 : image + 5] == [
        "-m",
        f"{inside}/UD-IQ4_XS/Next-UD-IQ4_XS-00001-of-00002.gguf",
        "--alias",
        "acme/Next-GGUF:UD-IQ4_XS",
    ]
    # Its projector (images), F16 first.
    assert args[args.index("--mmproj") + 1] == f"{inside}/mmproj-F16.gguf"
    assert "-hf" not in args
    assert "--jinja" in args and "--embeddings" not in args
    assert "nvidia.com/gpu=all" in args
    assert env["LLAMA_API_KEY"] == "sk-spark-7-x"
    assert env["HF_HOME"] == "/root/.cache/huggingface"
    assert env["CUDA_CACHE_PATH"].startswith("/root/.cache/huggingface/")
    assert "VLLM_API_KEY" not in env


def test_gguf_embeddings_answer_embeddings(agent, monkeypatch, tmp_path):
    # The header says it pools; or, in older conversions, the name.
    _install(tmp_path / "models", "acme/Vec-GGUF:Q8_0", gguf=_gguf("bert", "", 1))
    args, _env = _command(agent, monkeypatch, tmp_path, "acme/Vec-GGUF:Q8_0")
    assert args.count("--embeddings") == 1
    args, _env = _command(agent, monkeypatch, tmp_path, "acme/Embed-GGUF:Q8_0")
    assert args.count("--embeddings") == 1


def test_a_branch_is_served_by_vllm_at_that_branch(agent, monkeypatch, tmp_path):
    _install(tmp_path / "models", "acme/model@v2", commit="b")
    args, env = _command(agent, monkeypatch, tmp_path, "acme/model@v2")
    serve = args.index("serve")
    assert args[serve + 1 : serve + 4] == [
        "acme/model",
        "--served-model-name",
        "acme/model@v2",
    ]
    assert args[args.index("--revision") + 1] == "v2"
    assert args[args.index("--tokenizer-revision") + 1] == "v2"
    assert env["VLLM_API_KEY"] == "sk-spark-7-x"


def test_a_plain_model_is_served_as_before(agent, monkeypatch, tmp_path):
    args, _env = _command(agent, monkeypatch, tmp_path, "Qwen/Qwen3-8B")
    assert args[args.index("serve") + 1] == "Qwen/Qwen3-8B"
    assert "--revision" not in args


def test_llama_cpp_logs_count_as_steps(agent):
    log = (
        "llama_model_loader: loaded meta data with 40 key-value pairs\n"
        "load_tensors: offloaded 49/49 layers to GPU\n"
    )
    assert agent.startup_progress(log, 0, 180)[1] == "weights"
    log += "llama_context: n_ctx = 32768\n"
    assert agent.startup_progress(log, 0, 180)[1] == "gpu"
    log += "main: server is listening on http://0.0.0.0:8000\n"
    assert agent.startup_progress(log, 0, 180)[1] == "api"
    # What the image of November 2026 writes.
    log = "0.09.695 I srv    load_model: loading model 'acme/Next-GGUF:Q4'\n"
    assert agent.startup_progress(log, 0, 180)[1] == "weights"
    log += "1.12.448 I cmn          init: llama threadpool init, n_threads = 20\n"
    assert agent.startup_progress(log, 0, 180)[1] == "gpu"
    log += "1.45.727 I srv  server_run_i: model loaded\n"
    assert agent.startup_progress(log, 0, 180)[1] == "api"


def test_vllm_reads_the_weights_with_fastsafetensors(agent, monkeypatch, tmp_path):
    _snapshot(tmp_path / "models", "Qwen/Qwen3-8B", ["config.json", "m.safetensors"])
    args, _env = _command(agent, monkeypatch, tmp_path, "Qwen/Qwen3-8B")
    assert args[args.index("--load-format") + 1] == "fastsafetensors"
    assert "--safetensors-load-strategy" not in args


def test_huge_weight_files_are_read_ahead_instead(agent, monkeypatch, tmp_path):
    _snapshot(tmp_path / "models", "google/big", ["config.json", "m.safetensors"])
    monkeypatch.setattr(agent, "BIG_SHARD_GIB", 0.5 / 2**20)
    args, _env = _command(agent, monkeypatch, tmp_path, "google/big")
    assert "--load-format" not in args
    assert args[args.index("--safetensors-load-strategy") + 1] == "prefetch"


def test_a_model_not_installed_is_not_started(agent, monkeypatch, tmp_path):
    with pytest.raises(StopIteration):
        _command(agent, monkeypatch, tmp_path, "acme/new", install=False)


def _safetensors(path, tensors):
    """Write ``tensors`` ({name: bytes}) as a .safetensors file (U8)."""
    head, data = {"__metadata__": {"format": "pt"}}, b""
    for name, raw in tensors.items():
        head[name] = {
            "dtype": "U8",
            "shape": [len(raw)],
            "data_offsets": [len(data), len(data) + len(raw)],
        }
        data += raw
    text = json.dumps(head).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(len(text).to_bytes(8, "little") + text + data)


def _read_tensors(folder):
    out = {}
    for f in sorted(folder.glob("*.safetensors")):
        raw = f.read_bytes()
        size = int.from_bytes(raw[:8], "little")
        head = json.loads(raw[8 : 8 + size])
        head.pop("__metadata__", None)
        for name, info in head.items():
            a, b = info["data_offsets"]
            out[name] = (f.name, raw[8 + size + a : 8 + size + b])
    return out


def _big_model(tmp_path, repo="google/big", commit="a"):
    snap = _snapshot(tmp_path / "models", repo, ["config.json", "sub/x.json"], commit)
    _safetensors(
        snap / "model-00001-of-00002.safetensors", {"a": b"A" * 600, "b": b"B" * 1000}
    )
    _safetensors(
        snap / "model-00002-of-00002.safetensors", {"c": b"C" * 1400, "d": b"D" * 200}
    )
    (snap / "model.safetensors.index.json").write_text("{}")
    return snap


def test_big_weights_are_rewritten_in_pieces_byte_for_byte(agent, tmp_path):
    snap = _big_model(tmp_path)
    out = tmp_path / "out"
    agent.reshard(str(snap), str(out), piece=1600)
    got = _read_tensors(out)
    assert {k: v[1] for k, v in got.items()} == {
        "a": b"A" * 600,
        "b": b"B" * 1000,
        "c": b"C" * 1400,
        "d": b"D" * 200,
    }
    assert len({f for f, _raw in got.values()}) == 2
    index = json.loads((out / "model.safetensors.index.json").read_text())
    assert index["weight_map"] == {k: v[0] for k, v in got.items()}
    assert index["metadata"]["total_size"] == 3200
    assert (out / "config.json").exists() and (out / "sub" / "x.json").exists()
    assert not (tmp_path / "out.partial").exists()


def test_models_with_big_files_wait_for_pieces(agent, monkeypatch, tmp_path):
    root = str(tmp_path / "models")
    snap = _big_model(tmp_path)
    _snapshot(tmp_path / "models", "acme/small", ["config.json", "m.safetensors"])
    monkeypatch.setattr(agent, "BIG_SHARD_GIB", 1100 / 2**30)
    assert agent.to_reshard(root) == ["google/big"]
    out = tmp_path / "models" / "resharded" / "google--big" / "a"
    agent.reshard(str(snap), str(out), piece=1600)
    assert agent.to_reshard(root) == []
    assert agent.resharded_dir("google/big", root) == str(out)


def test_pieces_are_served_with_fastsafetensors(agent, monkeypatch, tmp_path):
    snap = _big_model(tmp_path)
    monkeypatch.setattr(agent, "BIG_SHARD_GIB", 1100 / 2**30)
    out = tmp_path / "models" / "resharded" / "google--big" / "a"
    agent.reshard(str(snap), str(out), piece=1600)
    args, _env = _command(agent, monkeypatch, tmp_path, "google/big")
    assert "/root/.cache/huggingface/resharded/google--big/a" in args
    assert args[args.index("--served-model-name") + 1] == "google/big"
    assert args[args.index("--load-format") + 1] == "fastsafetensors"


def test_pieces_of_models_gone_are_removed(agent, tmp_path):
    root = tmp_path / "models"
    _big_model(tmp_path)
    kept = root / "resharded" / "google--big" / "a"
    gone = root / "resharded" / "google--big" / "old"
    half = root / "resharded" / "google--big" / "a.partial"
    for d in (kept, gone, half):
        d.mkdir(parents=True)
    assert sorted(agent.stale_reshards(str(root))) == sorted([str(gone), str(half)])


def test_nothing_is_rewritten_while_a_model_starts(agent, monkeypatch, tmp_path):
    monkeypatch.setattr(agent, "ROOT", str(tmp_path))
    looked = []
    monkeypatch.setattr(agent, "to_reshard", lambda root: looked.append(root) or [])
    bot = agent.Agent({"SPARK_SESSIONS_ADDRESS": "10.0.0.1"})
    bot.shown["spark-s7-model"] = 10
    bot.split_big()
    assert looked == []
    bot.shown.clear()
    bot.split_big()
    assert len(looked) == 1


def test_out_of_memory_takes_a_session_first(agent, monkeypatch, tmp_path):
    args, _env = _command(agent, monkeypatch, tmp_path, "Qwen/Qwen3-8B")
    assert args[args.index("--oom-score-adj") + 1] == "1000"


def test_gguf_has_no_load_format(agent, monkeypatch, tmp_path):
    args, _env = _command(agent, monkeypatch, tmp_path, "acme/Next-GGUF:Q4_K_M")
    assert "--load-format" not in args


def test_what_vllm_compiles_is_kept_on_the_machine(agent, monkeypatch, tmp_path):
    args, _env = _command(agent, monkeypatch, tmp_path, "Qwen/Qwen3-8B")
    mounts = [args[i + 1] for i, a in enumerate(args) if a == "-v"]
    models = tmp_path / "models"
    assert f"{models}/compile-cache/vllm:/root/.cache/vllm" in mounts
    assert f"{models}/compile-cache/triton:/root/.triton" in mounts
    assert f"{models}:/root/.cache/huggingface" in mounts


def test_an_installed_model_is_served_without_the_hub(agent, monkeypatch, tmp_path):
    _args, env = _command(agent, monkeypatch, tmp_path, "Qwen/Qwen3-8B")
    assert env["HF_HUB_OFFLINE"] == "1"
    args, _env = _command(agent, monkeypatch, tmp_path, "acme/M-GGUF:Q8_0")
    assert "-hf" not in args and "-m" in args


TRACEBACK = """Loading fastsafetensors checkpoint shards:   0% Completed | 0/2
(EngineCore pid=318) Traceback (most recent call last):
  File "/usr/local/lib/python3.12/dist-packages/vllm/model_executor/model_loader/weight_utils.py", line 790, in fastsafetensors_weights_iterator
  File "/usr/local/lib/python3.12/dist-packages/fastsafetensors/loader.py", line 88, in copy_files_to_device
RuntimeError: unsupported dtype
"""
WARNING = (
    "/usr/local/lib/python3.12/dist-packages/fastsafetensors/copier/gds.py:253: "
    "UserWarning: GDS device node /dev/nvidia-fs0 not found\n"
    "Loading fastsafetensors checkpoint shards: 100% Completed | 3/3\n"
    "torch.OutOfMemoryError: CUDA out of memory\n"
)


def test_a_failure_in_fastsafetensors_is_told_apart(agent):
    assert agent.fast_load_failed(TRACEBACK)
    assert not agent.fast_load_failed(WARNING)


def test_what_fastsafetensors_cannot_read_starts_again_plainly(
    agent, monkeypatch, tmp_path
):
    monkeypatch.setattr(agent, "ROOT", str(tmp_path))
    calls = []

    def fake(*args, **kwargs):
        calls.append(args)
        return 0, TRACEBACK if args[0] == "logs" else ""

    monkeypatch.setattr(agent, "docker", fake)
    bot = agent.Agent({"SPARK_SESSIONS_ADDRESS": "10.0.0.1"})
    session = _session()
    out = bot.report(session, {"spark-s7-model": (7, False)})
    assert out["model"] == "starting"
    assert ("rm", "-f", "spark-s7-model") in calls
    assert "Qwen/Qwen3-8B" in bot.plain
    assert agent.Agent({"SPARK_SESSIONS_ADDRESS": "10.0.0.1"}).plain == {
        "Qwen/Qwen3-8B"
    }
    _install(tmp_path, "Qwen/Qwen3-8B")
    facts = agent.local_facts("Qwen/Qwen3-8B", str(tmp_path))
    args = agent.model_command(
        session, "32768", bot.runtimes[0], facts, bot.rules, str(tmp_path), fast=False
    )["args"]
    assert "--load-format" not in args
    assert "--safetensors-load-strategy" in args
    # Once plain, a second failure is shown as it is.
    out = bot.report(session, {"spark-s7-model": (7, False)})
    assert out["model"] == "failed"


# -- what goes wrong, for the admin -------------------------------------------

MAMBA = (
    "loading weights\n"
    "ValueError: max_num_seqs (256) exceeds available Mamba cache blocks (233)\n"
)


def _bot(agent, monkeypatch, tmp_path, logs=MAMBA, run=(0, "")):
    monkeypatch.setattr(agent, "ROOT", str(tmp_path))
    monkeypatch.setattr(agent, "STORAGE", str(tmp_path / "warehouse"))
    monkeypatch.setattr(agent, "MODELS", str(tmp_path / "models"))
    monkeypatch.setattr(agent.os, "chown", lambda *a: None)

    def fake(*args, **kwargs):
        if args[0] == "logs":
            return 0, logs
        if args[0] == "run":
            return run
        return 0, ""

    monkeypatch.setattr(agent, "docker", fake)
    bot = agent.Agent(
        {
            "SPARK_SESSIONS_ADDRESS": "10.0.0.1",
            "SPARK_SESSIONS_URL": "http://p/sessions/api/node/1",
        }
    )
    bot.plain.add("Qwen/Qwen3-8B")
    return bot


def test_a_model_that_dies_is_told_once(agent, monkeypatch, tmp_path):
    bot = _bot(agent, monkeypatch, tmp_path)
    for _ in range(3):
        out = bot.report(_session(), {"spark-s7-model": (7, False)})
        assert out["model"] == "failed"
    assert len(bot.problems) == 1
    p = bot.problems[0]
    assert p["kind"] == "model" and p["id"] == 7 and p["model"] == "Qwen/Qwen3-8B"
    assert "Mamba cache blocks" in p["summary"]
    assert "loading weights" in p["detail"]
    # Started again (a new container), a new failure is told again.
    bot.remove("spark-s7-model")
    bot.report(_session(), {"spark-s7-model": (7, False)})
    assert len(bot.problems) == 1  # the same words within ten minutes
    bot.last_told.clear()
    bot.remove("spark-s7-model")
    bot.report(_session(), {"spark-s7-model": (7, False)})
    assert len(bot.problems) == 2


def test_falling_back_to_the_plain_load_is_told(agent, monkeypatch, tmp_path):
    bot = _bot(agent, monkeypatch, tmp_path, logs=TRACEBACK)
    bot.plain.clear()
    bot.report(_session(), {"spark-s7-model": (7, False)})
    assert [p["kind"] for p in bot.problems] == ["slow_load"]
    assert "unsupported dtype" in bot.problems[0]["summary"]


def test_a_container_docker_cannot_start_is_told(agent, monkeypatch, tmp_path):
    bot = _bot(
        agent,
        monkeypatch,
        tmp_path,
        run=(125, "docker: Error response from daemon: no space left on device"),
    )
    _install(tmp_path / "models", "Qwen/Qwen3-8B")
    bot.start("spark-s7-model", _session())
    bot.start("spark-s7-lab", _session())
    assert [p["kind"] for p in bot.problems] == ["start", "start"]
    assert bot.problems[0]["summary"].startswith("spark-s7-model: ")
    assert bot.problems[1]["summary"].startswith("spark-s7-lab: ")
    assert "no space left" in bot.problems[0]["summary"]


def _ended(tmp_path, sid=9, storage=True):
    """The folder of a session that is over, with a file in its home."""
    folder = tmp_path / str(sid)
    (folder / "home").mkdir(parents=True)
    (folder / "home" / "notes.ipynb").write_text("{}")
    (folder / "owner.json").write_text(json.dumps({"uid": 2001, "user": "ana"}))
    if storage:
        (tmp_path / "warehouse" / "ana").mkdir(parents=True)
    return folder


def test_a_home_that_could_not_be_kept_stays_and_is_tried_again(
    agent, monkeypatch, tmp_path
):
    bot = _bot(agent, monkeypatch, tmp_path)
    folder = _ended(tmp_path)
    monkeypatch.setattr(
        bot,
        "as_owner",
        lambda *a, **k: (
            False,
            "Traceback (most recent call last):\nOSError: [Errno 5] Input/output error\n",
        ),
    )
    bot.saving.add(9)
    bot.save_then_delete(9, str(folder))
    # Its files are still there, and nothing was said to be kept.
    assert (folder / "home" / "notes.ipynb").exists() and not bot.saved
    assert 9 not in bot.saving
    p = bot.problems[0]
    assert p["kind"] == "save" and p["id"] == 9
    assert (
        "Input/output error" in p["summary"] and "stay on the machine" in p["summary"]
    )
    assert "try 2 of 3 in 30 min" in p["summary"]
    # tidy leaves it alone until the next try is due.
    started = []
    monkeypatch.setattr(bot, "save_then_delete", lambda *a: started.append(a))
    bot.tidy(set())
    assert started == []
    later = agent.save_after(str(folder))
    monkeypatch.setattr(agent.time, "time", lambda: later + 1)
    bot.tidy(set())
    for _ in range(50):
        if started:
            break
        time.sleep(0.01)
    assert started == [(9, str(folder))]


def test_a_home_is_set_aside_after_the_last_try(agent, monkeypatch, tmp_path):
    bot = _bot(agent, monkeypatch, tmp_path)
    folder = _ended(tmp_path)
    monkeypatch.setattr(
        bot, "as_owner", lambda *a, **k: (False, "it did not finish in 6 h")
    )
    for _ in range(agent.SAVE_TRIES):
        bot.last_told.clear()
        bot.save_then_delete(9, str(folder))
    aside = tmp_path / "9.unsaved"
    assert not folder.exists() and (aside / "home" / "notes.ipynb").exists()
    assert len(bot.problems) == agent.SAVE_TRIES
    last = bot.problems[-1]["summary"]
    assert "after 3 tries (it did not finish in 6 h)" in last
    assert str(aside) in last
    # A folder set aside is not a session tidy keeps any more.
    started = []
    monkeypatch.setattr(bot, "save_then_delete", lambda *a: started.append(a))
    bot.tidy(set())
    assert started == []


def test_a_home_is_kept_once_a_later_try_works(agent, monkeypatch, tmp_path):
    bot = _bot(agent, monkeypatch, tmp_path)
    folder = _ended(tmp_path)
    answers = iter([(False, "it did not finish in 6 h"), (True, "")])
    calls = []

    def as_owner(*args, **kwargs):
        calls.append((args, kwargs))
        return next(answers)

    monkeypatch.setattr(bot, "as_owner", as_owner)
    bot.save_then_delete(9, str(folder))
    assert folder.exists()
    bot.save_then_delete(9, str(folder))
    assert not folder.exists()
    assert bot.saved == [{"id": 9, "folder": "past-sessions/session-9"}]
    args, kwargs = calls[-1]
    assert args[1] == "save" and len(args) == 7
    assert kwargs["timeout"] == bot.save_hours * 3600


def test_nothing_is_deleted_while_the_storage_cannot_be_reached(
    agent, monkeypatch, tmp_path
):
    bot = _bot(agent, monkeypatch, tmp_path)
    folder = _ended(tmp_path, storage=False)
    bot.save_then_delete(9, str(folder))
    assert (folder / "home" / "notes.ipynb").exists()
    assert "cannot be reached" in bot.problems[0]["summary"]


def test_a_session_without_storage_is_only_deleted(agent, monkeypatch, tmp_path):
    bot = _bot(agent, monkeypatch, tmp_path)
    folder = _ended(tmp_path, storage=False)
    (tmp_path / "warehouse").mkdir()
    bot.save_then_delete(9, str(folder))
    assert not folder.exists() and not bot.problems and not bot.saved


def test_a_save_that_runs_out_of_time_says_so_plainly(agent, monkeypatch, tmp_path):
    bot = _bot(agent, monkeypatch, tmp_path)

    def slow(*a, **k):
        raise agent.subprocess.TimeoutExpired(a[0], k.get("timeout"))

    monkeypatch.setattr(agent.subprocess, "run", slow)
    ok, said = bot.as_owner(2001, "save", "/h", "/d", timeout=6 * 3600)
    assert not ok and said == "it did not finish in 6 h"


def test_a_model_that_cannot_be_rewritten_is_told(agent, monkeypatch, tmp_path):
    bot = _bot(agent, monkeypatch, tmp_path)

    def broken(snap, out):
        raise OSError("disk read error")

    monkeypatch.setattr(agent, "reshard", broken)
    monkeypatch.setattr(agent, "snapshot_dir", lambda *a: str(tmp_path / "snap"))
    bot.split_one("google/gemma-4-31B-it")
    p = bot.problems[0]
    assert p["kind"] == "reshard" and p["model"] == "google/gemma-4-31B-it"
    assert "disk read error" in p["summary"] and "Traceback" in p["detail"]


def test_problems_go_with_the_report_and_are_forgotten_once_heard(
    agent, monkeypatch, tmp_path
):
    bot = _bot(agent, monkeypatch, tmp_path)
    monkeypatch.setattr(agent, "cached_models", lambda *a: ["acme/here"])
    for n in range(agent.MAX_PROBLEMS + 10):
        bot.problem("agent", f"boom {n}")
    assert len(bot.problems) == agent.MAX_PROBLEMS
    assert bot.problems[0]["summary"] == "boom 10"  # the oldest go first
    sent = []

    class Answer:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b'{"sessions": []}'

    def post(req, timeout):
        sent.append(json.loads(req.data))
        return Answer()

    monkeypatch.setattr(agent.urllib.request, "urlopen", post)
    bot.timings = {"Qwen/Qwen3-8B": 54.0}
    bot.firsts = {"acme/new": [610.0, 15.0]}
    monkeypatch.setattr(agent, "snapshot_gib", lambda name, *a: 15.26)
    bot.talk([])
    assert len(sent[0]["problems"]) == agent.PROBLEMS_PER_REPORT
    # The start times go with the list of downloads, for the booking form.
    assert sent[0]["cached"] == ["acme/here"]
    assert sent[0]["start_times"] == {"Qwen/Qwen3-8B": 54.0}
    # And the first starts (downloading), with the size of each model.
    assert sent[0]["first_starts"] == {"acme/new": 610.0}
    # Every download has its size, started or not.
    assert sent[0]["sizes"] == {
        "acme/new": 15.0,
        "Qwen/Qwen3-8B": 15.3,
        "acme/here": 15.3,
    }
    # And the images the sessions run, for the machine's technical sheet.
    assert sent[0]["images"]["lab"] == bot.lab_image
    assert set(sent[0]["images"]) == {"lab", "vllm", "vllm_next", "llama"}
    assert len(bot.problems) == agent.MAX_PROBLEMS - agent.PROBLEMS_PER_REPORT

    def down(req, timeout):
        raise OSError("portal down")

    monkeypatch.setattr(agent.urllib.request, "urlopen", down)
    with pytest.raises(OSError):
        bot.talk([])
    assert len(bot.problems) == agent.MAX_PROBLEMS - agent.PROBLEMS_PER_REPORT


def test_a_model_server_takes_few_requests_at_once(agent, monkeypatch, tmp_path):
    args, _env = _command(agent, monkeypatch, tmp_path, "Qwen/Qwen3-8B")
    assert args[args.index("--max-num-seqs") + 1] == "32"
    args, _env = _command(agent, monkeypatch, tmp_path, "unsloth/Qwen3-8B-GGUF:Q4_K_M")
    assert "--max-num-seqs" not in args


def test_a_lab_cannot_gain_privileges_or_fork_without_end(agent, monkeypatch, tmp_path):
    seen = []
    bot = _bot(agent, monkeypatch, tmp_path)
    monkeypatch.setattr(agent, "docker", lambda *a, **k: seen.append(a) or (0, ""))
    monkeypatch.setattr(bot, "lab_image", "img")
    bot.start("spark-s7-lab", _session(mode="code", model=None))
    args = seen[-1]
    assert args[args.index("--security-opt") + 1] == "no-new-privileges"
    assert args[args.index("--cap-drop") + 1] == "ALL"
    assert int(args[args.index("--pids-limit") + 1]) > 0


TOP = """PID                 COMMAND
4100                bash -c jupyter lab
4200                python train.py --epochs 3
4300                ./xmrig -o pool.example:443 -u wallet
4400                /tmp/.x/update --url stratum+tcp://pool.example:3333
"""

# 10.0.0.2 talking to 1.2.3.4:3333 (established, inode 999) and listening on 8888.
NET = """  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode
   0: 0200000A:A1B2 04030201:0D05 01 00000000:00000000 00:00000000 00000000  2001        0 999 1
   1: 00000000:22B8 00000000:0000 0A 00000000:00000000 00:00000000 00000000  2001        0 555 1
   2: 0200000A:A1B3 04030201:01BB 01 00000000:00000000 00:00000000 00000000  2001        0 777 1
"""


def test_miners_are_known_by_name_or_by_pool_protocol(agent):
    assert [pid for pid, _ in agent.mining_processes(TOP)] == [4300, 4400]


def test_connections_to_a_pool_port_are_found(agent):
    assert agent.pool_connections(NET) == [("1.2.3.4:3333", "999")]


def test_a_miner_in_a_lab_is_killed_and_told(agent, monkeypatch, tmp_path):
    bot = _bot(agent, monkeypatch, tmp_path)
    monkeypatch.setattr(
        agent, "docker", lambda *a, **k: (0, TOP) if a[0] == "top" else (0, "")
    )
    killed = []
    monkeypatch.setattr(agent.os, "kill", lambda pid, sig: killed.append(pid))
    monkeypatch.setattr(agent, "socket_owners", lambda pids, inodes: set())
    session = _session(mode="code", model=None)
    bot.watch_mining([session], {"spark-s7-lab": (7, True)})
    assert sorted(killed) == [4300, 4400]
    assert [p["kind"] for p in bot.problems] == ["mining"]
    assert "xmrig" in bot.problems[0]["summary"] and bot.problems[0]["id"] == 7
    # Once a minute, not every round.
    bot.watch_mining([session], {"spark-s7-lab": (7, True)})
    assert sorted(killed) == [4300, 4400]


def test_a_lab_that_mines_nothing_is_left_alone(agent, monkeypatch, tmp_path):
    bot = _bot(agent, monkeypatch, tmp_path)
    top = "PID COMMAND\n4100 bash -c jupyter lab\n4200 python train.py\n"
    monkeypatch.setattr(agent, "docker", lambda *a, **k: (0, top))
    monkeypatch.setattr(agent.os, "kill", lambda *a: pytest.fail("killed"))
    bot.watch_mining([_session(mode="code")], {"spark-s7-lab": (7, True)})
    assert bot.problems == []


def test_gpu_use_and_processes_come_from_nvidia_smi(agent):
    assert agent.gpu_use("97\n") == 97
    assert agent.gpu_use("12\n100\n") == 100
    assert agent.gpu_use("[N/A]\n") is None and agent.gpu_use("") is None
    assert agent.gpu_processes("4300, /tmp/x\n4400\nno\n") == [4300, 4400]


def _gpu(agent, monkeypatch, use):
    clock = [1000.0]
    monkeypatch.setattr(agent.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        agent,
        "nvidia_smi",
        lambda q: f"{use[0]}\n" if "utilization" in q else "4300\n",
    )
    monkeypatch.setattr(
        agent,
        "who_runs",
        lambda pid, names=None: ("jfernandez", f"{pid} jfernandez: ./x"),
    )
    return clock


def test_a_gpu_flat_out_with_no_code_session_is_told_once(agent, monkeypatch, tmp_path):
    bot = _bot(agent, monkeypatch, tmp_path)
    use = [100]
    clock = _gpu(agent, monkeypatch, use)
    chat = _session()
    running = {"spark-s7-lab": (7, True), "spark-s7-model": (7, True)}
    for _ in range(30):
        bot.watch_gpu([chat], running)
        clock[0] += 60
    assert bot.problems == []
    bot.watch_gpu([chat], running)
    assert [p["kind"] for p in bot.problems] == ["gpu"]
    told = bot.problems[0]
    assert "100%" in told["summary"] and "jfernandez" in told["summary"]
    assert "4300 jfernandez: ./x" in told["detail"] and told["id"] == 7
    # Once while it lasts; again only after it stopped and came back.
    for _ in range(40):
        clock[0] += 60
        bot.watch_gpu([chat], running)
    assert len(bot.problems) == 1
    use[0] = 5
    clock[0] += 60
    bot.watch_gpu([chat], running)
    assert bot.busy_since is None


def test_a_busy_gpu_with_a_code_session_is_its_business(agent, monkeypatch, tmp_path):
    bot = _bot(agent, monkeypatch, tmp_path)
    clock = _gpu(agent, monkeypatch, [100])
    code = _session(mode="code", model=None)
    for _ in range(40):
        bot.watch_gpu([code], {"spark-s7-lab": (7, True)})
        clock[0] += 60
    assert bot.problems == []


def test_who_runs_says_the_user_and_the_command(agent):
    import pwd

    try:
        me = pwd.getpwuid(os.getuid()).pw_name
    except KeyError:  # a container with no name for this uid
        me = str(os.getuid())
    user, line = agent.who_runs(os.getpid())
    assert user == me
    assert line.startswith(f"{os.getpid()} {user}") and "python" in line


def test_a_lab_runs_on_its_own_network(agent, monkeypatch, tmp_path):
    seen = []
    bot = _bot(agent, monkeypatch, tmp_path)
    monkeypatch.setattr(agent, "docker", lambda *a, **k: seen.append(a) or (0, ""))
    bot.start("spark-s7-lab", _session(mode="code", model=None))
    args = seen[-1]
    assert args[args.index("--network") + 1] == agent.LAB_NETWORK


def test_no_lab_starts_without_its_network_rules(agent, monkeypatch, tmp_path):
    seen = []
    bot = _bot(agent, monkeypatch, tmp_path)
    monkeypatch.setattr(agent, "docker", lambda *a, **k: seen.append(a) or (0, ""))
    monkeypatch.setattr(agent, "guard_labs", lambda address: "no iptables")
    bot.start("spark-s7-lab", _session(mode="code", model=None))
    assert not any(a and a[0] == "run" for a in seen)
    assert bot.problems[-1]["kind"] == "agent"
    assert "no iptables" in bot.problems[-1]["summary"]
    # A model server needs no such rules.
    _install(tmp_path / "models", "Qwen/Qwen3-8B")
    bot.start("spark-s7-model", _session())
    assert any(a and a[0] == "run" for a in seen)


def test_a_lab_may_reach_its_models_dns_and_the_web_only(agent):
    rules = [" ".join(r) for r in agent.lab_rules("10.200.0.11")]
    assert rules[0].endswith("RELATED,ESTABLISHED -j RETURN")
    assert "--ctorigdst 10.200.0.11 --ctorigdstport 30000:44999 -j RETURN" in rules[1]
    web = next(i for i, r in enumerate(rules) if "80,443" in r)
    for net in ("10.0.0.0/8", "192.168.0.0/16", "150.214.188.0/24"):
        assert rules.index(f"-d {net} -j REJECT") < web
    assert rules[-1] == "-j REJECT"
    assert sum("--dport 53" in r for r in rules) == 2


def _firewall(agent, monkeypatch, network="br-sparklabs", chain=None, jump=True):
    """Fake docker and iptables; returns the calls made to each."""
    calls = {"docker": [], "iptables": []}
    state = {"chain": chain, "jump": jump}

    def docker(*a, **k):
        calls["docker"].append(a)
        if a[:2] == ("network", "inspect"):
            return (0, network + "\n") if network else (1, "no such network")
        return 0, ""

    def iptables(*a):
        calls["iptables"].append(a)
        if a[0] == "-S":
            if state["chain"] is None:
                return 1, "No chain"
            return 0, "\n".join(["-N SPARK-LABS"] + state["chain"])
        if a[0] == "-N":
            state["chain"] = []
        if a[0] == "-C" and a[1] == "DOCKER-USER":
            return (0, "") if state["jump"] else (1, "")
        if a[0] == "-C":
            return (0, "") if state["chain"] else (1, "")
        return 0, ""

    monkeypatch.setattr(agent, "docker", docker)
    monkeypatch.setattr(agent, "iptables", iptables)
    return calls


def test_the_guard_creates_network_chain_and_jump(agent, monkeypatch):
    monkeypatch.undo()
    calls = _firewall(agent, monkeypatch, network=None, jump=False)
    assert agent.guard_labs("10.200.0.11") == ""
    create = next(a for a in calls["docker"] if a[:2] == ("network", "create"))
    assert "com.docker.network.bridge.enable_icc=false" in create
    assert "com.docker.network.bridge.name=br-sparklabs" in create
    appended = [a for a in calls["iptables"] if a[0] == "-A"]
    assert len(appended) == len(agent.lab_rules("10.200.0.11"))
    assert (
        "-I",
        "DOCKER-USER",
        "1",
        "-i",
        "br-sparklabs",
        "-j",
        "SPARK-LABS",
    ) in calls["iptables"]


def test_the_guard_leaves_rules_in_place_alone(agent, monkeypatch):
    monkeypatch.undo()
    rules = agent.lab_rules("10.200.0.11")
    calls = _firewall(
        agent, monkeypatch, chain=[f"-A SPARK-LABS x{i}" for i in range(len(rules))]
    )
    assert agent.guard_labs("10.200.0.11") == ""
    assert not [a for a in calls["iptables"] if a[0] in ("-F", "-A", "-I")]
    assert not [a for a in calls["docker"] if a[:2] == ("network", "create")]


def test_the_guard_refills_a_chain_that_lost_rules(agent, monkeypatch):
    monkeypatch.undo()
    calls = _firewall(agent, monkeypatch, chain=["-A SPARK-LABS -j RETURN"])
    assert agent.guard_labs("10.200.0.11") == ""
    assert ("-F", "SPARK-LABS") in calls["iptables"]


def test_the_guard_will_not_use_a_network_on_another_bridge(agent, monkeypatch):
    monkeypatch.undo()
    _firewall(agent, monkeypatch, network="docker0")
    assert "br-sparklabs" in agent.guard_labs("10.200.0.11")


# -- models the usual vLLM cannot serve yet -----------------------------------

INVALID_CONFIG = (
    "(APIServer pid=1) INFO 11-23 10:00:01 [utils.py:300] non-default args: {}\n"
    "(APIServer pid=1) Traceback (most recent call last):\n"
    '(APIServer pid=1)   File "/usr/lib/python3/vllm/engine/arg_utils.py", line 1100\n'
    "(APIServer pid=1) pydantic_core._pydantic_core.ValidationError: 1 validation"
    " error for ModelConfig\n"
    "(APIServer pid=1)   Value error, The checkpoint you are trying to load has"
    " model type `inkling2_loop` but Transformers does not recognize this"
    " architecture. [type=value_error, input_value=ArgsKwargs((), {'model':"
    " 'thinkingmachines/Inkling-2-Mini'}), input_type=ArgsKwargs]\n"
    "(APIServer pid=1)     For further information visit"
    " https://errors.pydantic.dev/2.11/v/value_error\n"
)


def test_a_failed_check_says_why(agent):
    assert agent.last_words(INVALID_CONFIG) == (
        "ModelConfig: The checkpoint you are trying to load has model type"
        " `inkling2_loop` but Transformers does not recognize this architecture."
    )
    field = (
        "pydantic_core._pydantic_core.ValidationError: 2 validation errors for"
        " SchedulerConfig\n"
        "max_num_seqs\n"
        "  Input should be greater than 0 [type=greater_than, input_value=0]\n"
        "    For further information visit https://errors.pydantic.dev/x\n"
    )
    assert agent.last_words(field) == (
        "SchedulerConfig: max_num_seqs: Input should be greater than 0"
    )
    # A heading with nothing after it is shown as it is.
    alone = "ValidationError: 1 validation error for ModelConfig\n"
    assert agent.last_words(alone) == alone.strip()


INKLING_CONFIG = {
    "architectures": ["Inkling2LoopForConditionalGeneration"],
    "model_type": "inkling2_loop",
}
#: What the two vLLM images serve (a part): the usual one does not know
#: Inkling 2 yet, the newer one does.
CAPS = {
    "vllm": {
        "version": "0.29",
        "architectures": ["Qwen3ForCausalLM"],
        "model_types": ["qwen3"],
    },
    "vllm-next": {
        "version": "0.34",
        "architectures": ["Inkling2LoopForConditionalGeneration", "Qwen3ForCausalLM"],
        "model_types": ["inkling2_loop", "qwen3"],
    },
    "llama": {
        "version": "b13258",
        "architectures": ["qwen3", "qwen4"],
        "pre_tokenizers": ["qwen2", "qwen4"],
    },
}


def _inkling(tmp_path, root=None):
    snap = _snapshot(
        root or tmp_path,
        "thinkingmachines/Inkling-2-Mini",
        ["model-00001-of-00001.safetensors", "mtp.safetensors"],
    )
    (snap / "config.json").write_text(json.dumps(INKLING_CONFIG))
    return snap


def test_inkling_2_goes_to_the_runtime_that_knows_it_with_its_parsers(
    agent, monkeypatch, tmp_path
):
    _inkling(tmp_path, tmp_path / "models")
    args, env = _command(
        agent, monkeypatch, tmp_path, "thinkingmachines/Inkling-2-Mini", caps=CAPS
    )
    image = next(i for i, a in enumerate(args) if a.startswith("vllm/vllm-openai:"))
    # Its image's entrypoint is ``vllm serve``: the agent's ``vllm`` instead.
    assert args[args.index("--entrypoint") + 1] == "vllm"
    assert args[image + 1 : image + 3] == ["serve", "thinkingmachines/Inkling-2-Mini"]
    assert args[args.index("--reasoning-parser") + 1] == "inkling"
    assert args[args.index("--tool-call-parser") + 1] == "inkling"
    assert "--enable-auto-tool-choice" in args
    mounts = [args[i + 1] for i, a in enumerate(args) if a == "-v"]
    assert f"{tmp_path}/models/compile-cache/next/vllm:/root/.cache/vllm" in mounts
    assert env["VLLM_API_KEY"] == "sk-spark-7-x"
    # The usual models, on the usual image, as before.
    args, _env = _command(agent, monkeypatch, tmp_path, "Qwen/Qwen3-8B", caps=CAPS)
    image = next(i for i, a in enumerate(args) if a.startswith("nvcr.io/nvidia/vllm:"))
    assert "--entrypoint" not in args
    assert args[image + 1 : image + 3] == ["vllm", "serve"]
    mounts = [args[i + 1] for i, a in enumerate(args) if a == "-v"]
    assert f"{tmp_path}/models/compile-cache/vllm:/root/.cache/vllm" in mounts


def test_a_model_no_runtime_can_serve_fails_at_once_saying_why(
    agent, monkeypatch, tmp_path
):
    bot = _bot(agent, monkeypatch, tmp_path)
    bot.caps = dict(CAPS)
    _install(tmp_path / "models", "acme/Odd-GGUF:Q4_K_M", gguf=_gguf("qwen9", "qwen9"))
    session = _session(model="acme/Odd-GGUF:Q4_K_M")
    bot.start("spark-s7-model", session)
    out = bot.report(session, {})
    assert out["model"] == "failed"
    assert "does not know the architecture 'qwen9'" in out["detail"]
    assert [p["kind"] for p in bot.problems] == ["unsupported"]
    # A known architecture with a pre-tokenizer the build does not know.
    _install(tmp_path / "models", "acme/New-GGUF:Q8_0", gguf=_gguf("qwen4", "qwen5"))
    facts = agent.local_facts("acme/New-GGUF:Q8_0", str(tmp_path / "models"))
    runtime, why = agent.modelspec.choose(bot.runtimes_now(), facts)
    assert runtime is None and "pre-tokenizer 'qwen5'" in why


def test_what_a_runtime_serves_unknown_yet_does_not_stop_a_model(agent):
    facts = {"format": "gguf", "gguf_arch": "qwen4", "pre_tokenizer": "qwen4"}
    runtimes = [
        {"name": "vllm", "family": "vllm", "serves": "safetensors"},
        {"name": "llama", "family": "llama", "serves": "gguf"},
    ]
    runtime, why = agent.modelspec.choose(runtimes, facts)
    assert runtime["name"] == "llama" and why == ""


def test_an_image_can_be_set_in_place_of_the_pinned_one(agent, monkeypatch, tmp_path):
    monkeypatch.setattr(agent, "ROOT", str(tmp_path))
    bot = agent.Agent({"SPARK_SESSIONS_VLLM_NEXT_IMAGE": "vllm/vllm-openai:v0.35.0"})
    assert bot.image("vllm-next") == "vllm/vllm-openai:v0.35.0"
    # The rest stay pinned by digest.
    assert "@sha256:" in bot.image("vllm") and "@sha256:" in bot.image("llama")


def test_the_runtimes_are_data(agent, monkeypatch, tmp_path):
    monkeypatch.setattr(agent, "ROOT", str(tmp_path))
    data = tmp_path / "runtimes.json"
    data.write_text(
        json.dumps(
            {
                "runtimes": [
                    {
                        "name": "llama",
                        "family": "llama",
                        "serves": "gguf",
                        "image": "x/llama:1",
                    }
                ],
                "rules": [
                    {
                        "family": "llama",
                        "when": {"files": "chat.jinja"},
                        "args": ["--chat-template-file", "x"],
                    }
                ],
            }
        )
    )
    bot = agent.Agent({"SPARK_SESSIONS_RUNTIMES": str(data)})
    assert [r["name"] for r in bot.runtimes] == ["llama"]
    assert bot.rules[0]["args"][0] == "--chat-template-file"


def test_what_each_image_serves_is_read_once_per_image(agent, monkeypatch, tmp_path):
    monkeypatch.setattr(agent, "ROOT", str(tmp_path))
    probed = []
    monkeypatch.setattr(agent, "docker", lambda *a, **k: (0, "sha256:" + a[-1][-8:]))
    monkeypatch.setitem(
        agent.PROBES, "vllm", lambda image: probed.append(image) or {"version": "v"}
    )
    monkeypatch.setitem(
        agent.PROBES, "llama", lambda image: probed.append(image) or {"version": "l"}
    )
    bot = agent.Agent({})
    bot.probe_all()
    assert len(probed) == 3 and bot.caps["llama"] == {"version": "l"}
    again = agent.Agent({})
    again.probe_all()
    assert len(probed) == 3 and again.caps == bot.caps
    # The portal hears the capabilities once, and then only the versions.
    first = bot.runtime_report()
    assert all("capabilities" in r for r in first)
    for r in first:
        bot.caps_sent[r["name"]] = (
            agent._fingerprint(r["capabilities"]),
            time.monotonic(),
        )
    assert not any("capabilities" in r for r in bot.runtime_report())
    assert [r["version"] for r in bot.runtime_report()] == ["v", "v", "l"]
    # Half an hour later, again (in case the portal lost them).
    for name, (sent, when) in list(bot.caps_sent.items()):
        bot.caps_sent[name] = (sent, when - agent.CAPS_AGAIN - 1)
    assert all("capabilities" in r for r in bot.runtime_report())


def test_llama_cpp_capabilities_come_from_its_sources(agent):
    arch = (
        "static const std::map<llm_arch, const char *> LLM_ARCH_NAMES = {\n"
        '    { LLM_ARCH_LLAMA,  "llama"  },\n'
        '    { LLM_ARCH_QWEN4,  "qwen4"  },\n'
        '    { LLM_ARCH_UNKNOWN, "(unknown)" },\n'
        "};\n"
    )
    vocab = 'if (tokenizer_pre == "qwen2") {} else if (\n tokenizer_pre == "qwen4") {}'
    caps = agent.modelspec.llama_capabilities(arch, vocab)
    assert caps == {
        "architectures": ["llama", "qwen4"],
        "pre_tokenizers": ["qwen2", "qwen4"],
    }
    with pytest.raises(ValueError):
        agent.modelspec.llama_capabilities("", vocab)


def test_only_the_files_the_index_names_are_rewritten(agent, tmp_path):
    snap = _snapshot(
        tmp_path / "models", "thinkingmachines/Inkling-2-Mini", ["config.json"]
    )
    _safetensors(
        snap / "model-00001-of-00001.safetensors",
        {"a": b"A" * 600, "b": b"B" * 1000},
    )
    _safetensors(snap / "mtp.safetensors", {"mtp.x": b"M" * 300})
    (snap / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "a": "model-00001-of-00001.safetensors",
                    "b": "model-00001-of-00001.safetensors",
                }
            }
        )
    )
    out = tmp_path / "out"
    agent.reshard(str(snap), str(out), piece=700)
    index = json.loads((out / "model.safetensors.index.json").read_text())
    assert sorted(index["weight_map"]) == ["a", "b"]
    assert index["metadata"]["total_size"] == 1600
    assert (out / "mtp.safetensors").read_bytes() == (
        snap / "mtp.safetensors"
    ).read_bytes()
    assert not any("mtp" in f for f in index["weight_map"].values())


def test_a_model_without_its_weights_is_not_downloaded(agent, tmp_path):
    # A start that failed before the weights left config.json only: the next
    # one must be allowed to download them (no HF_HUB_OFFLINE).
    _snapshot(tmp_path, "thinkingmachines/Inkling-2-Mini", ["config.json"])
    # An index that names a file not here yet.
    half = _snapshot(
        tmp_path, "acme/half", ["config.json", "model-00001-of-00002.safetensors"]
    )
    (half / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "a": "model-00001-of-00002.safetensors",
                    "b": "model-00002-of-00002.safetensors",
                }
            }
        )
    )
    _snapshot(tmp_path, "acme/whole", ["config.json", "model.safetensors"])
    _snapshot(tmp_path, "acme/whole", ["config.json"], "b", "v2")
    assert agent.cached_models(str(tmp_path)) == ["acme/whole"]


def test_a_model_downloaded_only_in_part_waits_for_its_install(
    agent, monkeypatch, tmp_path
):
    _snapshot(tmp_path / "models", "thinkingmachines/Inkling-2-Mini", ["config.json"])
    with pytest.raises(StopIteration):
        _command(
            agent,
            monkeypatch,
            tmp_path,
            "thinkingmachines/Inkling-2-Mini",
            install=False,
        )


# -- a group's data, read only -------------------------------------------------


def _roots(tmp_path):
    datos = tmp_path / "datos"
    (datos / "team" / "notes").mkdir(parents=True)
    (tmp_path / "secret").mkdir()
    return datos


def test_only_folders_under_the_roots_are_shared(agent, tmp_path):
    datos = _roots(tmp_path)
    (datos / "escape").symlink_to(tmp_path / "secret")
    session = _session(
        shared=[
            {"name": "team", "path": str(datos / "team")},
            {"name": "team", "path": str(datos / "team")},  # once
            {"name": "out", "path": str(tmp_path / "secret")},  # not under a root
            {"name": "link", "path": str(datos / "escape")},  # a link out of it
            {"name": "up", "path": str(datos / "team" / ".." / "..")},
            {"name": "gone", "path": str(datos / "nope")},  # not there
            {"name": "rel", "path": "datos/team"},  # not absolute
            {"name": "Bad Name", "path": str(datos / "team")},
            {"name": "../x", "path": str(datos / "team")},
            "not a dict",
        ]
    )
    assert agent.shared_folders(session, [str(datos)]) == [
        ("team", str(datos / "team"))
    ]
    assert agent.shared_folders(session, []) == []  # no roots, nothing
    assert agent.shared_folders(_session(), [str(datos)]) == []


def _lab_args(agent, monkeypatch, tmp_path, session, roots):
    monkeypatch.setattr(agent, "ROOT", str(tmp_path / "root"))
    monkeypatch.setattr(agent, "STORAGE", str(tmp_path / "warehouse"))
    monkeypatch.setattr(agent.os, "chown", lambda *a: None)
    calls = []
    monkeypatch.setattr(agent, "docker", lambda *a, **k: (calls.append(a), (0, ""))[1])
    bot = agent.Agent(
        {"SPARK_SESSIONS_ADDRESS": "10.0.0.1", "SPARK_SESSIONS_SHARED_ROOTS": roots}
    )
    bot.start("spark-s7-lab", session)
    return [a for a in calls if "run" in a][-1]


def test_the_lab_mounts_the_groups_data_read_only(agent, monkeypatch, tmp_path):
    datos = _roots(tmp_path)
    session = _session(
        mode="code",
        model=None,
        shared=[
            {"name": "team", "path": str(datos / "team")},
            {"name": "out", "path": str(tmp_path / "secret")},
        ],
    )
    args = _lab_args(agent, monkeypatch, tmp_path, session, f" {datos} , ")
    assert f"{datos / 'team'}:/lab/groups/team:ro" in args
    assert not any("secret" in str(a) for a in args)
    script = args[-1]
    assert 'ln -sfn /lab/groups/team "$HOME/groups/team"' in script
    notebook = json.loads(
        (tmp_path / "root" / "7" / "home" / "Welcome.ipynb").read_text()
    )
    assert "`groups/team`" in "".join(notebook["cells"][0]["source"])


def test_without_roots_on_the_machine_nothing_is_shared(agent, monkeypatch, tmp_path):
    datos = _roots(tmp_path)
    session = _session(shared=[{"name": "team", "path": str(datos / "team")}])
    args = _lab_args(agent, monkeypatch, tmp_path, session, "")
    assert not any("/lab/groups" in str(a) for a in args)
    assert "groups" not in args[-1]


def test_the_groups_data_is_never_kept_with_the_home(agent, tmp_path):
    assert "groups" in agent.NOT_SAVED_TOP


# -- memory of a lab that runs --------------------------------------------

CID = "a" * 64


def test_a_lab_has_what_was_booked_for_code_and_16_gb_beside_a_model(agent):
    assert agent.lab_memory_gb(_session(mode="code", memory_gb=32)) == 32
    assert agent.lab_memory_gb(_session(mode="code", memory_gb=2)) == 4
    assert agent.lab_memory_gb(_session()) == 16


def test_memory_in_use_leaves_out_the_cache_nobody_touched(agent):
    stat = "anon 100\ninactive_file 300\nactive_file 50\n"
    assert agent.memory_used(1000, stat) == 700
    assert agent.memory_used(1000, "anon 100\n") == 1000
    assert agent.memory_used(100, "inactive_file 300\n") == 0


@pytest.mark.parametrize(
    "folder,current,key",
    [
        (f"system.slice/docker-{CID}.scope", "memory.current", "inactive_file"),
        (f"docker/{CID}", "memory.current", "inactive_file"),
        (f"memory/docker/{CID}", "memory.usage_in_bytes", "total_inactive_file"),
    ],
)
def test_the_memory_of_a_container_is_read_from_its_cgroup(
    agent, tmp_path, folder, current, key
):
    where = tmp_path / folder
    where.mkdir(parents=True)
    (where / current).write_text("5000\n")
    (where / "memory.stat").write_text(f"{key} 1000\n")
    assert agent.cgroup_memory_used(CID, str(tmp_path)) == 4000
    assert agent.cgroup_memory_used("b" * 64, str(tmp_path)) is None


def test_gpu_memory_by_process_comes_from_nvidia_smi(agent):
    text = "4300, 30000\n4400, [N/A]\nno, 1\n4500, 12\n"
    assert agent.gpu_memory(text) == {4300: 30000, 4500: 12}


def _lab(agent, monkeypatch, tmp_path, limit_gb, update=(0, "")):
    """A bot with a code lab running under ``limit_gb``; the docker calls
    it makes are kept."""
    calls = []

    def fake(*args, **kwargs):
        calls.append(args)
        if args[0] == "inspect":
            return 0, f"{CID} {limit_gb * 2**30}\n"
        if args[0] == "update":
            return update
        return 0, ""

    monkeypatch.setattr(agent, "ROOT", str(tmp_path))
    monkeypatch.setattr(agent, "docker", fake)
    monkeypatch.setattr(agent, "nvidia_smi", lambda *q: "4300, 2048\n4400, 100\n")
    monkeypatch.setattr(
        agent, "container_of", lambda pid: CID if pid == 4300 else "c" * 64
    )
    monkeypatch.setattr(agent, "cgroup_memory_used", lambda cid: 3 * 2**30)
    bot = agent.Agent({"SPARK_SESSIONS_ADDRESS": "10.0.0.1"})
    return bot, calls


RUNNING = {"spark-s7-lab": (7, True)}


def test_a_lab_whose_booking_changed_gets_its_new_memory(agent, monkeypatch, tmp_path):
    bot, calls = _lab(agent, monkeypatch, tmp_path, 64)
    bot.fit_memory([_session(mode="code", model=None, memory_gb=16)], RUNNING)
    assert (
        "update",
        "--memory",
        "16g",
        "--memory-swap",
        "32g",
        "spark-s7-lab",
    ) in calls
    assert bot.memory[7] == {
        "memory_limit_mb": 16 * 1024,
        "gpu_memory_mb": 2048,
        "memory_used_mb": 3 * 1024,
    }


def test_a_lab_with_what_was_booked_is_left_alone(agent, monkeypatch, tmp_path):
    bot, calls = _lab(agent, monkeypatch, tmp_path, 32)
    bot.fit_memory([_session(mode="code", model=None, memory_gb=32)], RUNNING)
    assert not [c for c in calls if c[0] == "update"]
    assert bot.memory[7]["memory_limit_mb"] == 32 * 1024


def test_a_lab_beside_a_model_or_stopped_is_not_looked_at(agent, monkeypatch, tmp_path):
    bot, calls = _lab(agent, monkeypatch, tmp_path, 64)
    bot.fit_memory([_session()], RUNNING)
    bot.fit_memory([_session(mode="code", model=None)], {"spark-s7-lab": (7, False)})
    assert calls == [] and bot.memory == {}


def test_a_change_docker_refuses_is_told_and_the_old_limit_reported(
    agent, monkeypatch, tmp_path
):
    bot, _calls = _lab(agent, monkeypatch, tmp_path, 64, update=(1, "no such cgroup"))
    bot.fit_memory([_session(mode="code", model=None, memory_gb=16)], RUNNING)
    assert bot.memory[7]["memory_limit_mb"] == 64 * 1024
    assert [p["kind"] for p in bot.problems] == ["agent"]
    assert "no such cgroup" in bot.problems[0]["summary"]


def test_what_a_lab_uses_goes_with_its_report(agent, monkeypatch, tmp_path):
    bot, _calls = _lab(agent, monkeypatch, tmp_path, 32)
    monkeypatch.setattr(bot, "http_ok", lambda *a, **k: True)
    session = _session(mode="code", model=None, memory_gb=32)
    bot.fit_memory([session], RUNNING)
    report = bot.report(session, RUNNING)
    assert report["console"] == "ready"
    assert report["memory_used_mb"] == 3 * 1024 and report["gpu_memory_mb"] == 2048


# -- helpers ------------------------------------------------------------------

HELPER_SOURCE = """
LOOK = "cat /tmp/notes.log; pgrep notes >/dev/null && echo __running__"
STOP = "pkill notes; true"
ENV = ("-e", "NOTES=1")


def start(sid):
    return f"notes --session {sid} > /tmp/notes.log"


def state(said, running):
    if running:
        return ("ready", said) if "open" in said else ("starting", "")
    return "failed", said or "stopped"
"""


def _helpers_folder(tmp_path, source=HELPER_SOURCE, name="notes"):
    folder = tmp_path / "helpers"
    folder.mkdir(mode=0o755, exist_ok=True)
    (folder / f"{name}.py").write_text(source)
    (folder / f"{name}.py").chmod(0o644)
    return folder


def test_helpers_are_loaded_only_when_nobody_else_may_write_them(agent, tmp_path):
    me = os.getuid()
    folder = _helpers_folder(tmp_path)
    (folder / "half.py").write_text("LOOK = ''\n")
    (folder / "Bad-Name.py").write_text(HELPER_SOURCE)
    (folder / "broken.py").write_text("raise RuntimeError('no')\n")
    (folder / "notes.txt").write_text("not a module")
    found = agent.load_helpers(str(folder), owner=me)
    assert list(found) == ["notes"]
    assert found["notes"].start(7) == "notes --session 7 > /tmp/notes.log"

    (folder / "notes.py").chmod(0o666)
    assert agent.load_helpers(str(folder), owner=me) == {}
    (folder / "notes.py").chmod(0o644)
    folder.chmod(0o777)
    assert agent.load_helpers(str(folder), owner=me) == {}
    folder.chmod(0o755)
    # Not the owner it should be (root, on a machine): nothing.
    assert agent.load_helpers(str(folder), owner=me + 1) == {}
    assert agent.load_helpers(str(tmp_path / "none"), owner=me) == {}


class _Lab:
    """docker, as far as a lab's helper goes: whether it runs and what it
    said, and every command given."""

    def __init__(self, helper):
        self.helper = helper
        self.running, self.said, self.calls = False, "", []

    def __call__(self, *args, timeout=60):
        self.calls.append(args)
        if args[0] == "exec" and "-d" in args:
            self.running, self.said = True, ""
            return 0, ""
        if args[0] == "exec" and args[-1] == self.helper.LOOK:
            return 0, self.said + "\n" + ("__running__\n" if self.running else "")
        if args[0] == "exec" and args[-1] == self.helper.STOP:
            self.running, self.said = False, ""
            return 0, ""
        return 0, ""

    def started(self):
        return [c for c in self.calls if c[0] == "exec" and "-d" in c]

    def stopped(self):
        return [c for c in self.calls if c[-1] == self.helper.STOP]


def _helper_bot(agent, monkeypatch, tmp_path):
    bot = _bot(agent, monkeypatch, tmp_path)
    bot.helpers = agent.load_helpers(str(_helpers_folder(tmp_path)), owner=os.getuid())
    lab = _Lab(bot.helpers["notes"])
    monkeypatch.setattr(agent, "docker", lab)
    return bot, lab


RUNNING = {"spark-s7-lab": (7, True)}


def _code(**helpers):
    return _session(mode="code", model=None, helpers=helpers)


def test_a_helper_starts_when_asked_and_says_how_it_goes(agent, monkeypatch, tmp_path):
    bot, lab = _helper_bot(agent, monkeypatch, tmp_path)
    session = _code(notes=1700000000)
    bot.tend_helpers([session], RUNNING)
    [start] = lab.started()
    assert start[:5] == ("exec", "-d", "-e", "NOTES=1", "spark-s7-lab")
    assert start[-1] == "notes --session 7 > /tmp/notes.log"
    assert bot.helper_states[(7, "notes")] == ("starting", "")

    lab.said = "open at http://x"
    bot.tend_helpers([session], RUNNING)
    assert bot.helper_states[(7, "notes")] == ("ready", "open at http://x")
    out = bot.report(session, {})
    assert out["helpers"] == {
        "notes": {"state": "ready", "detail": "open at http://x", "for": 1700000000}
    }
    assert len(lab.started()) == 1  # started once


def test_a_helper_no_longer_asked_for_is_stopped(agent, monkeypatch, tmp_path):
    bot, lab = _helper_bot(agent, monkeypatch, tmp_path)
    bot.tend_helpers([_code(notes=1)], RUNNING)
    bot.tend_helpers([_code()], RUNNING)
    assert len(lab.stopped()) == 1 and not lab.running
    assert (7, "notes") not in bot.helper_states
    assert "helpers" not in bot.report(_code(), {})


def test_asking_again_starts_the_helper_again(agent, monkeypatch, tmp_path):
    bot, lab = _helper_bot(agent, monkeypatch, tmp_path)
    bot.tend_helpers([_code(notes=1)], RUNNING)
    lab.running, lab.said = False, "error: it timed out"
    bot.tend_helpers([_code(notes=1)], RUNNING)
    assert bot.helper_states[(7, "notes")] == ("failed", "error: it timed out")
    bot.tend_helpers([_code(notes=2)], RUNNING)
    assert len(lab.started()) == 2
    assert bot.helper_states[(7, "notes")] == ("starting", "")


def test_an_agent_that_started_again_keeps_or_stops_what_runs(
    agent, monkeypatch, tmp_path
):
    bot, lab = _helper_bot(agent, monkeypatch, tmp_path)
    lab.running, lab.said = True, "open"
    bot.tend_helpers([_code(notes=5)], RUNNING)
    assert lab.started() == [] and bot.helper_states[(7, "notes")][0] == "ready"

    other, lab2 = _helper_bot(agent, monkeypatch, tmp_path)
    lab2.running = True
    other.tend_helpers([_code()], RUNNING)
    assert len(lab2.stopped()) == 1
    # Looked at once: no more looks while nothing is asked.
    other.tend_helpers([_code()], RUNNING)
    assert len(lab2.calls) == 2


def test_a_lab_that_goes_stops_its_helpers_first(agent, monkeypatch, tmp_path):
    bot, lab = _helper_bot(agent, monkeypatch, tmp_path)
    bot.tend_helpers([_code(notes=1)], RUNNING)
    bot.remove("spark-s7-lab")
    stop = next(i for i, c in enumerate(lab.calls) if c[-1] == lab.helper.STOP)
    rm = next(i for i, c in enumerate(lab.calls) if c[:2] == ("rm", "-f"))
    assert stop < rm and (7, "notes") not in bot.helper_asks
    bot.remove("spark-s7-model")
    assert len(lab.stopped()) == 1


def test_no_lab_no_helper(agent, monkeypatch, tmp_path):
    bot, lab = _helper_bot(agent, monkeypatch, tmp_path)
    bot.tend_helpers([_code(notes=1)], {})
    assert lab.calls == []


def test_a_helper_this_machine_does_not_have_is_reported(agent, monkeypatch, tmp_path):
    bot, lab = _helper_bot(agent, monkeypatch, tmp_path)
    session = _code(other=3)
    bot.tend_helpers([session], RUNNING)
    assert bot.report(session, {})["helpers"] == {
        "other": {
            "state": "failed",
            "detail": "this machine does not have it",
            "for": 3,
        }
    }


def test_what_a_helper_reads_is_kept_short_and_printable(agent):
    class Loud:
        @staticmethod
        def state(said, running):
            return "ready\x1b", "x" * 500 + "\n"

    assert agent.helper_state(Loud, "", True) == ("ready", "x" * 300)


# -- installing models, and copying them between the machines ------------------


def _hub_layout(root, repo, files, commit="c" * 40, shared=False):
    """A model as the Hub's downloads leave it: its files in blobs/ under
    their hash, the snapshot's links to them, the ref. ``shared``: as newer
    huggingface_hub leaves it, each entry of blobs/ a link into a store all
    repos share (hub/blobs/<2>/<name>), named by another hash."""
    import hashlib

    base = root / "hub" / ("models--" + repo.replace("/", "--"))
    snap = base / "snapshots" / commit
    (base / "blobs").mkdir(parents=True, exist_ok=True)
    for rel, raw in files.items():
        blob = hashlib.sha256(raw).hexdigest()
        if shared:
            other = hashlib.sha256(b"xet" + raw).hexdigest()
            store = root / "hub" / "blobs" / other[:2] / other
            store.parent.mkdir(parents=True, exist_ok=True)
            store.write_bytes(raw)
            (base / "blobs" / blob).symlink_to(os.path.relpath(store, base / "blobs"))
        else:
            (base / "blobs" / blob).write_bytes(raw)
        (snap / rel).parent.mkdir(parents=True, exist_ok=True)
        (snap / rel).symlink_to(
            os.path.relpath(base / "blobs" / blob, (snap / rel).parent)
        )
    (base / "refs").mkdir(exist_ok=True)
    (base / "refs" / "main").write_text(commit)
    return snap


QWEN_FILES = {
    "config.json": json.dumps(
        {"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3"}
    ).encode(),
    "model.safetensors": b"W" * 5000,
    "tokenizer.json": b"{}",
}


def test_a_model_is_copied_whole_and_checked(agent, tmp_path):
    there, here = tmp_path / "there", tmp_path / "here"
    _hub_layout(there, "Qwen/Qwen3-8B", QWEN_FILES)
    manifest = agent.peer_manifest("Qwen/Qwen3-8B", str(there))
    assert manifest["commit"] == "c" * 40
    assert {f["path"] for f in manifest["files"]} == set(QWEN_FILES)
    assert all(len(f["blob"]) == 64 for f in manifest["files"])
    snap = there / "hub" / "models--Qwen--Qwen3-8B" / "snapshots" / ("c" * 40)
    moved = []
    agent.copy_from_peer(
        manifest, lambda rel: open(snap / rel, "rb"), str(here), moved.append
    )
    assert sum(moved) == sum(len(v) for v in QWEN_FILES.values())
    assert agent.cached_models(str(here)) == ["Qwen/Qwen3-8B"]
    assert agent.local_facts("Qwen/Qwen3-8B", str(here))["architectures"] == [
        "Qwen3ForCausalLM"
    ]
    # Copied again: what is here whole is not sent again.
    agent.copy_from_peer(manifest, lambda rel: pytest.fail("sent again"), str(here))


def test_a_model_in_a_shared_store_is_copied_by_its_content_hash(agent, tmp_path):
    """Newer huggingface_hub links each blob into a store shared by every
    repo, named by Xet's hash: the copy is checked against the name in the
    repo's blobs/ (the content's sha256), not that of the store's file."""
    import hashlib

    there, here = tmp_path / "there", tmp_path / "here"
    snap = _hub_layout(there, "Qwen/Qwen3-8B", QWEN_FILES, shared=True)
    manifest = agent.peer_manifest("Qwen/Qwen3-8B", str(there))
    assert {f["path"]: f["blob"] for f in manifest["files"]} == {
        rel: hashlib.sha256(raw).hexdigest() for rel, raw in QWEN_FILES.items()
    }
    assert agent.blob_bytes("Qwen/Qwen3-8B", str(there)) == sum(
        len(v) for v in QWEN_FILES.values()
    )
    agent.copy_from_peer(manifest, lambda rel: open(snap / rel, "rb"), str(here))
    assert agent.cached_models(str(here)) == ["Qwen/Qwen3-8B"]


def test_a_damaged_file_is_not_kept(agent, tmp_path):
    import io

    there, here = tmp_path / "there", tmp_path / "here"
    _hub_layout(there, "Qwen/Qwen3-8B", QWEN_FILES)
    manifest = agent.peer_manifest("Qwen/Qwen3-8B", str(there))

    def damaged(rel):
        return io.BytesIO(b"X" * len(QWEN_FILES[rel]))

    with pytest.raises(OSError, match="damaged"):
        agent.copy_from_peer(manifest, damaged, str(here))
    base = here / "hub" / "models--Qwen--Qwen3-8B"
    assert not list((base / "blobs").iterdir())
    assert not (base / "refs" / "main").exists()
    assert agent.cached_models(str(here)) == []


def test_a_manifest_cannot_write_outside_the_cache(agent, tmp_path):
    import io

    for bad in (
        {
            "repo": "Qwen/Qwen3-8B",
            "commit": "c" * 40,
            "files": [{"path": "../../x", "blob": "", "size": 1}],
        },
        {"repo": "../x", "commit": "c" * 40, "files": []},
        {"repo": "Qwen/Qwen3-8B", "commit": "../x", "files": []},
        {"repo": "Qwen/Qwen3-8B", "commit": "c" * 40, "revision": "../x", "files": []},
        {
            "repo": "Qwen/Qwen3-8B",
            "commit": "c" * 40,
            "files": [{"path": "a", "blob": "../../b", "size": 1}],
        },
    ):
        with pytest.raises(OSError):
            agent.copy_from_peer(bad, lambda rel: io.BytesIO(b"x"), str(tmp_path))
    assert not (tmp_path.parent / "x").exists()


def test_the_other_machine_is_served_the_models_with_the_token(
    agent, monkeypatch, tmp_path
):
    there, here = tmp_path / "there", tmp_path / "here"
    _hub_layout(there, "Qwen/Qwen3-8B", QWEN_FILES)
    monkeypatch.setattr(agent, "ROOT", str(tmp_path / "root"))
    monkeypatch.setattr(agent, "MODELS", str(there))
    serving = agent.Agent(
        {
            "SPARK_AGENT_TOKEN": "tok",
            "SPARK_SESSIONS_LINK": "127.0.0.1",
            "SPARK_SESSIONS_PEER_PORT": "0",
        }
    )
    server = serving.serve_peers()
    try:
        port = server.server_address[1]
        asking = agent.Agent(
            {
                "SPARK_AGENT_TOKEN": "tok",
                "SPARK_SESSIONS_PEERS": "127.0.0.1",
                "SPARK_SESSIONS_PEER_PORT": str(port),
            }
        )
        manifest = asking.peer_get("127.0.0.1", "/v1/model", "Qwen/Qwen3-8B")
        assert manifest["repo"] == "Qwen/Qwen3-8B"
        assert asking.peer_get("127.0.0.1", "/v1/model", "acme/none") is None
        agent.copy_from_peer(
            manifest,
            lambda rel: asking.peer_open("127.0.0.1", "Qwen/Qwen3-8B", rel),
            str(here),
        )
        assert agent.cached_models(str(here)) == ["Qwen/Qwen3-8B"]
        # Without the token, nothing; nor files the model does not list.
        stranger = agent.Agent(
            {"SPARK_AGENT_TOKEN": "nope", "SPARK_SESSIONS_PEER_PORT": str(port)}
        )
        with pytest.raises(agent.urllib.error.HTTPError) as e:
            stranger.peer_get("127.0.0.1", "/v1/model", "Qwen/Qwen3-8B")
        assert e.value.code == 401
        with pytest.raises(agent.urllib.error.HTTPError) as e:
            asking.peer_open("127.0.0.1", "Qwen/Qwen3-8B", "../../../etc/passwd")
        assert e.value.code == 404
    finally:
        server.shutdown()
        server.server_close()


def _installer_bot(agent, monkeypatch, tmp_path, env=None):
    monkeypatch.setattr(agent, "ROOT", str(tmp_path / "root"))
    monkeypatch.setattr(agent, "MODELS", str(tmp_path / "models"))
    # A disk with room (the test machine's may have less than the spare).
    monkeypatch.setattr(
        agent.shutil, "disk_usage", lambda path: type("U", (), {"free": 2**50})()
    )
    (tmp_path / "models").mkdir(exist_ok=True)
    bot = agent.Agent({"SPARK_AGENT_TOKEN": "tok", **(env or {})})
    bot.caps = dict(CAPS)
    return bot


def test_the_models_of_the_sessions_are_installed_first(agent, monkeypatch, tmp_path):
    bot = _installer_bot(agent, monkeypatch, tmp_path)
    _install(tmp_path / "models", "acme/here")
    began = []

    class Thread:
        def __init__(self, target, args, daemon):
            self.args = args

        def start(self):
            began.append(self.args[0])

        def is_alive(self):
            return True

    monkeypatch.setattr(agent.threading, "Thread", Thread)
    bot.installer.want(["acme/now"], ["acme/here", "acme/later", "acme/now", "../bad"])
    assert bot.installer.order == ["acme/now", "acme/here", "acme/later"]
    bot.installer.tick()
    assert began == ["acme/now"]
    # One at a time.
    bot.installer.tick()
    assert began == ["acme/now"]


def test_a_model_is_copied_from_the_other_machine_before_the_hub(
    agent, monkeypatch, tmp_path
):
    bot = _installer_bot(
        agent, monkeypatch, tmp_path, {"SPARK_SESSIONS_PEERS": "10.100.80.1"}
    )
    there = tmp_path / "there"
    snap = _hub_layout(there, "Qwen/Qwen3-8B", QWEN_FILES)
    manifest = agent.peer_manifest("Qwen/Qwen3-8B", str(there))
    monkeypatch.setattr(bot, "peer_get", lambda peer, path, name: manifest)
    monkeypatch.setattr(
        bot, "peer_open", lambda peer, name, rel: open(snap / rel, "rb")
    )
    monkeypatch.setattr(
        agent.modelspec, "facts_on_hub", lambda *a, **k: pytest.fail("asked the Hub")
    )
    bot.installer.install("Qwen/Qwen3-8B")
    assert agent.cached_models(str(tmp_path / "models")) == ["Qwen/Qwen3-8B"]
    assert bot.installer.report() == {}
    assert bot.problems == []


def test_a_model_no_runtime_here_can_serve_is_not_downloaded(
    agent, monkeypatch, tmp_path
):
    bot = _installer_bot(agent, monkeypatch, tmp_path)
    monkeypatch.setattr(
        agent.modelspec,
        "facts_on_hub",
        lambda *a, **k: {
            "name": "acme/Odd-GGUF:Q4_K_M",
            "format": "gguf",
            "gguf_arch": "qwen9",
            "pre_tokenizer": "",
            "bytes": 10,
        },
    )
    monkeypatch.setattr(
        agent.subprocess, "Popen", lambda *a, **k: pytest.fail("downloaded")
    )
    bot.installer.install("acme/Odd-GGUF:Q4_K_M")
    state = bot.installer.report()["acme/odd-gguf:q4_k_m"]
    assert state["state"] == "unsupported"
    assert "qwen9" in state["error"]
    assert [p["kind"] for p in bot.problems] == ["unsupported"]
    # A session waiting for it is told at once.
    out = bot.report(_session(model="acme/Odd-GGUF:Q4_K_M"), {})
    assert out["model"] == "failed" and "qwen9" in out["detail"]


def test_a_failed_install_is_tried_again_later(agent, monkeypatch, tmp_path):
    bot = _installer_bot(agent, monkeypatch, tmp_path)

    def down(*a, **k):
        raise OSError("the Hub is down")

    monkeypatch.setattr(agent.modelspec, "facts_on_hub", down)
    bot.installer.install("acme/m")
    state = bot.installer.states["acme/m"]
    assert state["state"] == "failed" and state["tries"] == 1
    assert state["after"] - time.monotonic() > agent.INSTALL_RETRY[0] - 5
    assert [p["kind"] for p in bot.problems] == ["install"]
    bot.installer.want(["acme/m"], [])
    bot.installer.tick()
    assert bot.installer.thread is None


def test_no_install_fills_the_disk(agent, monkeypatch, tmp_path):
    bot = _installer_bot(agent, monkeypatch, tmp_path)
    monkeypatch.setattr(
        agent.shutil, "disk_usage", lambda path: type("U", (), {"free": 120 * 2**30})()
    )
    with pytest.raises(OSError, match="no room"):
        bot.installer.room("acme/m", 30 * 2**30)
    bot.installer.room("acme/m", 10 * 2**30)


def test_a_session_waiting_for_its_model_sees_the_install(agent, monkeypatch, tmp_path):
    bot = _installer_bot(agent, monkeypatch, tmp_path)
    bot.installer.states["qwen/qwen3-8b"] = {
        "state": "copying",
        "done": 6 * 2**30,
        "total": 16 * 2**30,
        "source": "machine 10.100.80.1",
        "began": time.monotonic() - 20,
    }
    out = bot.report(_session(), {})
    assert out["model"] == "starting"
    assert out["progress"] == 37
    assert out["detail"] == (
        "installing the model from machine 10.100.80.1: 6.0 of 16.0 GiB"
    )
    assert 25 <= out["eta"] <= 40


def test_a_model_is_started_once_installed(agent, monkeypatch, tmp_path):
    bot = _installer_bot(agent, monkeypatch, tmp_path)
    started = []
    monkeypatch.setattr(agent, "present", lambda: {})
    monkeypatch.setattr(bot, "talk", lambda reports: ([_session()], ["acme/other"]))
    monkeypatch.setattr(bot, "start", lambda name, session: started.append(name))
    monkeypatch.setattr(bot, "tidy", lambda ids: None)
    monkeypatch.setattr(bot.installer, "tick", lambda here=None: None)
    monkeypatch.setattr(bot, "report", lambda session, containers: {})
    bot.cycle([])
    assert "spark-s7-model" not in started
    assert bot.installer.order == ["Qwen/Qwen3-8B", "acme/other"]
    _install(tmp_path / "models", "Qwen/Qwen3-8B")
    bot.cycle([])
    assert "spark-s7-model" in started


def test_the_portal_hears_the_runtimes_and_the_installs(agent, monkeypatch, tmp_path):
    bot = _installer_bot(agent, monkeypatch, tmp_path)
    bot.url = "http://p/sessions/api/node/1"
    sent = []

    class Answer:
        def read(self):
            return json.dumps({"sessions": [], "models": ["acme/a"]}).encode()

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def urlopen(req, timeout):
        sent.append(json.loads(req.data))
        return Answer()

    monkeypatch.setattr(agent.urllib.request, "urlopen", urlopen)
    bot.installer.states["acme/a"] = {"state": "failed", "error": "no room", "tries": 1}
    assert bot.talk([]) == ([], ["acme/a"])
    runtimes = {r["name"]: r for r in sent[0]["runtimes"]}
    assert runtimes["vllm-next"]["capabilities"] == CAPS["vllm-next"]
    assert runtimes["llama"]["version"] == "b13258"
    assert sent[0]["installing"] == {"acme/a": {"state": "failed", "error": "no room"}}
    bot.next_cache = 0
    bot.talk([])
    assert not any("capabilities" in r for r in sent[1]["runtimes"])
