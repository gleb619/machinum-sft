"""Offline tests for scripts/soup_adapters.py: the identity gate and the delta arithmetic.

`main` must refuse a pair whose base, rank, target modules or scaling differ, because averaging
those deltas is arithmetic on unrelated directions. The numeric tests need torch and skip where
the dev venv has none; `--self-check` runs inside the worker image.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "soup_adapters.py"


def load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("soup_adapters", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


soup_adapters = load_script()


def adapter_config(**overrides: object) -> dict[str, object]:
    config: dict[str, object] = {
        "peft_type": "LORA",
        "base_model_name_or_path": "Qwen/Qwen3.5-4B",
        "r": 32,
        "lora_alpha": 16,
        "target_modules": "(?:.*?q_proj|k_proj)",
        "bias": "none",
        "use_dora": False,
        "use_rslora": False,
        "fan_in_fan_out": False,
        "rank_pattern": {},
        "alpha_pattern": {},
        "modules_to_save": [],
    }
    config.update(overrides)
    return config


def write_adapter(directory: Path, config: dict[str, object]) -> Path:
    directory.mkdir(parents=True)
    (directory / "adapter_config.json").write_text(json.dumps(config), encoding="utf-8")
    return directory


def test_identical_configs_have_no_problems() -> None:
    assert soup_adapters.identity_problems(adapter_config(), adapter_config()) == []


@pytest.mark.parametrize(
    "overrides",
    [
        {"base_model_name_or_path": "Qwen/Qwen3.5-8B"},
        {"r": 16},
        {"lora_alpha": 32},
        {"target_modules": "(?:.*?q_proj)"},
        {"use_dora": True},
        {"bias": "all"},
        {"peft_type": "ADALORA"},
    ],
)
def test_every_incompatible_field_is_named(overrides: dict[str, object]) -> None:
    problems = soup_adapters.identity_problems(adapter_config(), adapter_config(**overrides))
    assert len(problems) == 1
    assert next(iter(overrides)) in problems[0]


def test_half_a_lora_pair_is_refused() -> None:
    keys = ["m.q_proj.lora_A.weight", "m.q_proj.lora_B.weight", "m.k_proj.lora_A.weight"]
    with pytest.raises(soup_adapters.SoupError, match="one LoRA half"):
        soup_adapters.module_keys(keys)


def test_module_keys_pairs_both_halves() -> None:
    keys = ["m.q_proj.lora_A.weight", "m.q_proj.lora_B.weight"]
    assert soup_adapters.module_keys(keys) == {
        "m.q_proj": ("m.q_proj.lora_A.weight", "m.q_proj.lora_B.weight")
    }


def test_soup_config_bakes_the_scaling_into_the_weights() -> None:
    config = soup_adapters.soup_config(adapter_config(), 32)
    assert (config["r"], config["lora_alpha"]) == (32, 32)
    assert soup_adapters.adapter_scale(config) == 1.0
    assert config["rank_pattern"] == {}


def test_dry_run_reports_the_mismatch_and_writes_nothing(tmp_path: Path) -> None:
    first = write_adapter(tmp_path / "a", adapter_config())
    second = write_adapter(tmp_path / "b", adapter_config(r=16))
    out = tmp_path / "soup"
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--a",
            str(first),
            "--b",
            str(second),
            "--out",
            str(out),
            "--dry-run",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    report = json.loads(result.stdout)
    assert report["averageable"] is False
    assert report["problems"] == ["r: 32 != 16"]
    assert not out.exists()


def test_existing_output_directory_is_never_overwritten(tmp_path: Path) -> None:
    first = write_adapter(tmp_path / "a", adapter_config())
    out = write_adapter(tmp_path / "soup", adapter_config())
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--a", str(first), "--b", str(first), "--out", str(out)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    assert "refusing to overwrite" in result.stderr


def test_self_check_proves_the_rebuild(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    report = soup_adapters.self_check()
    assert report["single_delta_error"] <= soup_adapters.RECONSTRUCTION_TOLERANCE
    assert report["averaged_delta_error"] <= soup_adapters.RECONSTRUCTION_TOLERANCE


def test_identical_adapters_soup_to_themselves(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    torch.manual_seed(3)
    rank, in_features, out_features = 8, 40, 24
    first_a = torch.randn(rank, in_features)
    first_b = torch.randn(out_features, rank)
    new_a, new_b, _, error = soup_adapters.soup_module(
        first_a, first_b, first_a, first_b, 0.5, rank
    )
    expected = 0.5 * (first_b @ first_a)
    assert soup_adapters._relative_delta_error(new_a, new_b, expected) < 1e-5
    assert error < 1e-6
