"""The machine agent's decisions, without docker or a network."""

import importlib.util
from pathlib import Path

import pytest

AGENT = Path(__file__).resolve().parents[2] / "agent" / "spark_sessions.py"


@pytest.fixture(scope="module")
def agent():
    spec = importlib.util.spec_from_file_location("spark_sessions", AGENT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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


def test_the_welcome_notebook_is_in_english(agent):
    text = str(agent.welcome_notebook(_session()))
    assert "Your Spark session" in text and "models-readonly/" in text


def test_the_welcome_notebook_fits_the_booking(agent):
    model = agent.welcome_notebook(_session())
    code = agent.welcome_notebook(_session(mode="code", model=None))
    assert "openai" in str(model) and "Qwen/Qwen3-8B" in str(model)
    assert "torch" in str(code)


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


def test_the_home_is_kept_without_caches_links_or_big_files(agent, tmp_path):
    home, dst = tmp_path / "home", tmp_path / "kept"
    (home / "work").mkdir(parents=True)
    (home / "work" / "notes.ipynb").write_text("{}")
    (home / "work" / "big.bin").write_bytes(b"x" * 300)
    (home / ".cache" / "pip").mkdir(parents=True)
    (home / ".cache" / "pip" / "wheel").write_text("w")
    (home / "work" / ".ipynb_checkpoints").mkdir()
    (home / "storage").symlink_to("/lab/storage")
    (home / "models-readonly").symlink_to("/lab/models")
    (home / "work" / "link").symlink_to("notes.ipynb")
    copied, skipped = agent.copy_home(str(home), str(dst), 10_000, 200)
    assert (dst / "work" / "notes.ipynb").read_text() == "{}"
    assert (dst / "work" / "link").is_symlink()
    assert not (dst / ".cache").exists()
    assert not (dst / "work" / ".ipynb_checkpoints").exists()
    assert not (dst / "storage").exists() and not (dst / "models-readonly").exists()
    assert skipped == ["work/big.bin"] and copied == 2


def test_what_goes_past_the_cap_is_listed(agent, tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    for name in ("a", "b", "c"):
        (home / name).write_bytes(b"x" * 100)
    copied, skipped = agent.copy_home(str(home), str(tmp_path / "kept"), 250, 1000)
    assert copied == 200 and skipped == ["c"]
    note = agent.saved_note({"id": 4, "what": "JupyterLab"}, skipped, 2, 10)
    assert "session 4" in note and "  c" in note


def test_a_continued_session_brings_back_its_files_once(agent):
    script = agent.lab_script(_session(restore="session-4"))
    assert "/lab/storage/past-sessions/session-4/." in script
    assert ".spark-restored" in script
    assert script.index("cp -a") < script.index("jupyter lab")
    # Only a well-formed name reaches the shell.
    assert "cp -a" not in agent.lab_script(_session(restore="x; rm -rf /"))
    assert "cp -a" not in agent.lab_script(_session())


def _started(agent, monkeypatch, tmp_path, name, env=None):
    """Start ``name`` with docker faked; returns its env file as a dict."""
    monkeypatch.setattr(agent, "ROOT", str(tmp_path))
    monkeypatch.setattr(agent, "STORAGE", str(tmp_path / "almacen"))
    monkeypatch.setattr(agent.os, "chown", lambda *a: None)
    monkeypatch.setattr(agent, "docker", lambda *a, **k: (0, ""))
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
