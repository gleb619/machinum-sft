"""Offline tests for scripts/lane: argument parsing, refusals, dry-run safety.

No docker, no GPU, no network: the scripts get a throwaway HOME with stand-in `docker` and
`curl` on PATH that only record that they were called.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

LANE_DIR = Path(__file__).resolve().parents[1] / "scripts" / "lane"
CODER = LANE_DIR / "coder-lane.sh"
INSTALL = LANE_DIR / "install.sh"
COLDSTART = LANE_DIR / "vllm-coldstart.sh"
TRANSLATE = LANE_DIR / "translate-lane.sh"


def sandbox(tmp_path: Path) -> dict[str, str]:
    """Return an environment with a fake HOME and recording docker/curl on PATH."""
    home = tmp_path / "home"
    (home / "BIN").mkdir(parents=True)
    for tool, body in {
        "docker": '#!/bin/sh\nprintf "%s\\n" "$*" >> "$HOME/docker-called"\nexit 1\n',
        "curl": '#!/bin/sh\nprintf "000"\nexit 0\n',
    }.items():
        path = home / "BIN" / tool
        path.write_text(body, encoding="utf-8")
        path.chmod(0o755)
    return {
        "HOME": str(home),
        "PATH": "/usr/bin:/bin",
        "CODER_LANE_PORT": "59999",
        "CODER_LANE_DRY_RUN": "0",
    }


def run(script: Path, *args: str, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(script), *args], capture_output=True, text=True, env=env, timeout=60
    )


@pytest.mark.parametrize("script", [CODER, INSTALL, COLDSTART, TRANSLATE])
def test_scripts_parse(script: Path) -> None:
    assert subprocess.run(["bash", "-n", str(script)], capture_output=True).returncode == 0


def test_no_subcommand_prints_usage(tmp_path: Path) -> None:
    proc = run(CODER, env=sandbox(tmp_path))
    assert proc.returncode == 2
    assert "usage: coder-lane.sh warm" in proc.stderr


@pytest.mark.parametrize("args", [("warm", "gpt"), ("switch",), ("switch", "tgi")])
def test_bad_arguments_refuse_before_touching_docker(tmp_path: Path, args: tuple[str, ...]) -> None:
    env = sandbox(tmp_path)
    proc = run(CODER, *args, env=env)
    assert proc.returncode == 2
    assert "usage" in proc.stderr or "unknown engine" in proc.stderr
    assert not Path(env["HOME"], "docker-called").exists()


def test_dry_run_warm_starts_nothing(tmp_path: Path) -> None:
    env = sandbox(tmp_path)
    env["CODER_LANE_DRY_RUN"] = "1"
    env["CODER_LANE_LANE_SH"] = str(tmp_path / "lane.sh")
    (tmp_path / "lane.sh").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    proc = run(CODER, "warm", "vllm", env=env)
    assert proc.returncode == 0, proc.stderr
    assert "plan: bash" in proc.stdout and "vllm" in proc.stdout
    assert "[dry-run]" in proc.stdout
    assert not Path(env["HOME"], "docker-called").exists()


def test_dry_run_stop_reports_one_health_code(tmp_path: Path) -> None:
    env = sandbox(tmp_path)
    env["CODER_LANE_DRY_RUN"] = "1"
    proc = run(CODER, "stop", env=env)
    assert proc.returncode == 0, proc.stderr
    assert "health=000" in proc.stdout
    assert "000000" not in proc.stdout


def test_dry_run_warm_honours_the_config_engine(tmp_path: Path) -> None:
    env = sandbox(tmp_path)
    env["CODER_LANE_DRY_RUN"] = "1"
    (tmp_path / "lane.sh").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    env["CODER_LANE_LANE_SH"] = str(tmp_path / "lane.sh")
    conf = Path(env["HOME"], ".config", "coder-lane.conf")
    conf.parent.mkdir(parents=True)
    conf.write_text("CODER_LANE_ENGINE=vllm\n", encoding="utf-8")
    proc = run(CODER, "warm", env=env)
    assert proc.returncode == 0, proc.stderr
    assert "plan: bash" in proc.stdout and "vllm" in proc.stdout


def test_install_dry_run_reports_units_and_writes_nothing(tmp_path: Path) -> None:
    env = sandbox(tmp_path)
    proc = run(INSTALL, "--dry-run", env=env)
    assert proc.returncode == 0, proc.stderr
    assert "BIN/coder-lane.sh" in proc.stdout
    assert "systemd/user/coder-lane.service" in proc.stdout
    assert not Path(env["HOME"], "BIN", "coder-lane.sh").exists()


def test_install_refuses_to_clobber_a_foreign_script(tmp_path: Path) -> None:
    env = sandbox(tmp_path)
    target = Path(env["HOME"], "BIN", "coder-lane.sh")
    target.write_text("#!/bin/bash\n# the operator's own script\n", encoding="utf-8")
    proc = run(INSTALL, "--dry-run", env=env)
    assert proc.returncode == 2
    assert "refusing to overwrite" in proc.stderr
    assert target.read_text(encoding="utf-8").startswith("#!/bin/bash\n# the operator")


def translate_sandbox(tmp_path: Path) -> dict[str, str]:
    env = sandbox(tmp_path)
    env["TRANSLATE_LANE_DRY_RUN"] = "1"
    env["TRANSLATE_LANE_STATE_DIR"] = str(tmp_path / "state")
    env["TRANSLATE_LANE_PORT"] = "59998"
    env["TRANSLATE_LANE_CODER_PORT"] = "59997"
    return env


def test_translate_no_subcommand_prints_usage(tmp_path: Path) -> None:
    proc = run(TRANSLATE, env=translate_sandbox(tmp_path))
    assert proc.returncode == 2
    assert "usage: translate-lane.sh warm" in proc.stderr


def test_translate_dry_run_warm_touches_neither_docker_nor_the_coder_lane(tmp_path: Path) -> None:
    env = translate_sandbox(tmp_path)
    proc = run(TRANSLATE, "warm", env=env)
    assert proc.returncode == 0, proc.stderr
    assert "--name gemma-llama" in proc.stdout
    assert ":/models/model.gguf:ro" in proc.stdout
    assert "nothing started" in proc.stdout
    assert not Path(env["HOME"], "docker-called").exists()


def test_translate_dry_run_stop_names_the_coder_restore(tmp_path: Path) -> None:
    env = translate_sandbox(tmp_path)
    proc = run(TRANSLATE, "stop", env=env)
    assert proc.returncode == 0, proc.stderr
    assert "docker start vllm-coder" in proc.stdout
    assert "nothing restored" in proc.stdout
    assert not Path(env["HOME"], "docker-called").exists()


def test_translate_install_refuses_to_clobber_a_foreign_script(tmp_path: Path) -> None:
    env = translate_sandbox(tmp_path)
    target = Path(env["HOME"], "BIN", "translate-lane.sh")
    target.write_text("#!/bin/bash\n# the operator's own script\n", encoding="utf-8")
    proc = run(TRANSLATE, "install", env=env)
    assert proc.returncode == 2
    assert "refusing to overwrite" in proc.stderr
    assert target.read_text(encoding="utf-8").startswith("#!/bin/bash\n# the operator")


def test_translate_install_dry_run_writes_nothing(tmp_path: Path) -> None:
    env = translate_sandbox(tmp_path)
    proc = run(TRANSLATE, "install", env=env)
    assert proc.returncode == 0, proc.stderr
    assert "BIN/translate-lane.sh" in proc.stdout
    assert not Path(env["HOME"], "BIN", "translate-lane.sh").exists()


def extract_function(script: Path, name: str) -> str:
    lines = script.read_text(encoding="utf-8").splitlines()
    header = f"{name}() {{"
    start = next((i for i, line in enumerate(lines) if line.startswith(header)), None)
    assert start is not None, f"{name} missing from {script.name}"
    for end in range(start + 1, len(lines)):
        if lines[end] == "}":
            return "\n".join(lines[start : end + 1])
    raise AssertionError(f"{name} is not closed")


def test_ollama_tags_reads_the_plain_ps_table(tmp_path: Path) -> None:
    header = "NAME ID SIZE PROCESSOR CONTEXT UNTIL RUNNER"
    row = "gemma4:latest dc35e8d9c606 5.2 GB 100% GPU 32768 16 minutes from now x"
    harness = (
        extract_function(TRANSLATE, "ollama_tags")
        + f'\ndocker() {{ printf "%s\\n" "{header}" "{row}"; }}\n'
        + "ollama_tags\n"
    )
    proc = subprocess.run(["bash", "-c", harness], capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "gemma4:latest"


def test_free_ollama_never_passes_format_to_ollama_ps() -> None:
    assert "ollama ps --format" not in TRANSLATE.read_text(encoding="utf-8")


def test_install_from_the_installed_copy_refuses_instead_of_claiming_unchanged(
    tmp_path: Path,
) -> None:
    env = translate_sandbox(tmp_path)
    installed = Path(env["HOME"], "BIN", "translate-lane.sh")
    installed.write_text(TRANSLATE.read_text(encoding="utf-8"), encoding="utf-8")
    installed.chmod(0o755)
    proc = run(installed, "install", env={**env, "TRANSLATE_LANE_DRY_RUN": "0"})
    assert proc.returncode == 2
    assert "compares a copy with itself" in proc.stderr
