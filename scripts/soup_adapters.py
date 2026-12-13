"""Average two LoRA deltas and truncate the result back to a rank.

`ΔW = B·A` is rebuilt for every adapted module, averaged 50/50, truncated to `--rank` by one SVD
of the 2r×2r QR core, and written as a new peft adapter whose scaling is exactly 1.0.

    scripts/soup_adapters.py --a out/w8/adapter --b out/w10-counts/adapter \
        --out out/w8w10-soup/adapter --rank 32 --json
    scripts/soup_adapters.py --self-check --json

Runs on CPU. Torch is imported inside the numeric functions, so the identity check and the plan
are testable without it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any

CONFIG_NAME = "adapter_config.json"
WEIGHTS_NAME = "adapter_model.safetensors"
META_NAME = "soup_meta.json"
LORA_A = ".lora_A.weight"
LORA_B = ".lora_B.weight"
COPIED_FILES = (
    "chat_template.jinja",
    "tokenizer.json",
    "tokenizer_config.json",
    "processor_config.json",
)
IDENTITY_KEYS = (
    "peft_type",
    "base_model_name_or_path",
    "r",
    "lora_alpha",
    "target_modules",
    "bias",
    "use_dora",
    "use_rslora",
    "fan_in_fan_out",
    "rank_pattern",
    "alpha_pattern",
    "modules_to_save",
)
NORM_TOLERANCE = 0.10
RECONSTRUCTION_TOLERANCE = 1e-4


class SoupError(RuntimeError):
    """A pair that cannot be averaged, or a soup that failed its own checks."""


def read_config(adapter: Path) -> dict[str, Any]:
    config_path = adapter / CONFIG_NAME
    if not config_path.is_file():
        raise SoupError(f"{adapter} has no {CONFIG_NAME}")
    return json.loads(config_path.read_text(encoding="utf-8"))


def adapter_scale(config: dict[str, Any]) -> float:
    return float(config["lora_alpha"]) / float(config["r"])


def identity_problems(first: dict[str, Any], second: dict[str, Any]) -> list[str]:
    """Every config field that makes the two deltas incomparable, one line each."""
    problems = [
        f"{key}: {first.get(key)!r} != {second.get(key)!r}"
        for key in IDENTITY_KEYS
        if first.get(key) != second.get(key)
    ]
    if first.get("peft_type") != "LORA":
        problems.append(f"peft_type is {first.get('peft_type')!r}, not LORA")
    if int(first.get("r") or 0) < 1:
        problems.append(f"rank {first.get('r')!r} is not positive")
    if problems == [] and adapter_scale(first) != adapter_scale(second):
        problems.append("adapter scaling differs")
    return problems


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def module_keys(keys: list[str]) -> dict[str, tuple[str, str]]:
    """Map `prefix` to its (lora_A key, lora_B key); a prefix missing one half is refused."""
    halves: dict[str, dict[str, str]] = {}
    for key in keys:
        for suffix, side in ((LORA_A, "a"), (LORA_B, "b")):
            if key.endswith(suffix):
                halves.setdefault(key[: -len(suffix)], {})[side] = key
    incomplete = sorted(prefix for prefix, half in halves.items() if len(half) != 2)
    if incomplete:
        raise SoupError(f"{len(incomplete)} module(s) carry one LoRA half: {incomplete[:3]}")
    return {prefix: (half["a"], half["b"]) for prefix, half in sorted(halves.items())}


def load_state(adapter: Path) -> dict[str, Any]:
    from safetensors.torch import load_file

    weights = adapter / WEIGHTS_NAME
    if not weights.is_file():
        raise SoupError(f"{adapter} has no {WEIGHTS_NAME}")
    return load_file(str(weights), device="cpu")


def soup_module(
    lora_a_first: Any,
    lora_b_first: Any,
    lora_a_second: Any,
    lora_b_second: Any,
    scale: float,
    rank: int,
) -> tuple[Any, Any, Any, float]:
    """Rebuild one module's averaged delta; returns (A, B, singular values, truncation error)."""
    import torch

    torch_dtype = torch.float32
    first_a = lora_a_first.to(torch_dtype)
    first_b = lora_b_first.to(torch_dtype)
    second_a = lora_a_second.to(torch_dtype)
    second_b = lora_b_second.to(torch_dtype)
    stacked_b = torch.cat([first_b, second_b], dim=1)
    stacked_a = torch.cat([first_a, second_a], dim=0)
    left, left_core = torch.linalg.qr(stacked_b)
    right, right_core = torch.linalg.qr(stacked_a.T)
    core = (left_core @ right_core.T) * (0.5 * scale)
    u, singular, vh = torch.linalg.svd(core)
    kept = min(rank, int(singular.numel()))
    roots = singular[:kept].clamp_min(0).sqrt()
    new_b = (left @ u[:, :kept]) * roots
    new_a = roots[:, None] * (vh[:kept] @ right.T)
    error = _truncation_error(singular, kept)
    return new_a.contiguous(), new_b.contiguous(), singular, error


def _truncation_error(singular: Any, kept: int) -> float:
    total = float((singular**2).sum())
    dropped = float((singular[kept:] ** 2).sum())
    return 0.0 if total == 0 else (dropped / total) ** 0.5


def _relative_delta_error(new_a: Any, new_b: Any, expected: Any) -> float:
    import torch

    rebuilt = new_b.to(torch.float32) @ new_a.to(torch.float32)
    denominator = float(torch.linalg.matrix_norm(expected))
    if denominator == 0:
        return 0.0
    return float(torch.linalg.matrix_norm(rebuilt - expected)) / denominator


def soup(
    first_adapter: Path,
    second_adapter: Path,
    rank: int,
    *,
    sample_modules: int = 3,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    import torch

    first_config = read_config(first_adapter)
    second_config = read_config(second_adapter)
    problems = identity_problems(first_config, second_config)
    if problems:
        raise SoupError("adapters are not averageable: " + "; ".join(problems))
    first_state = load_state(first_adapter)
    second_state = load_state(second_adapter)
    first_modules = module_keys(list(first_state))
    second_modules = module_keys(list(second_state))
    if sorted(first_modules) != sorted(second_modules):
        missing = sorted(set(first_modules) ^ set(second_modules))
        raise SoupError(f"module sets differ, {len(missing)} key(s) e.g. {missing[:3]}")
    scale = adapter_scale(first_config)
    kept_energy = 0.0
    total_energy = 0.0
    worst_module = ""
    worst_error = 0.0
    sampled: list[dict[str, Any]] = []
    new_state: dict[str, Any] = {}
    for prefix in sorted(first_modules):
        key_a, key_b = first_modules[prefix]
        new_a, new_b, singular, error = soup_module(
            first_state[key_a],
            first_state[key_b],
            second_state[key_a],
            second_state[key_b],
            scale,
            rank,
        )
        new_state[key_a] = new_a
        new_state[key_b] = new_b
        energy = float((singular**2).sum())
        total_energy += energy
        kept_energy += energy * (1.0 - error**2)
        if error > worst_error:
            worst_module, worst_error = prefix, error
        if len(sampled) < sample_modules:
            sampled.append(
                {
                    "module": prefix,
                    "predicted_error": error,
                    "achieved_error": _sampled_error(
                        torch,
                        new_a,
                        new_b,
                        first_state[key_a],
                        first_state[key_b],
                        second_state[key_a],
                        second_state[key_b],
                        scale,
                    ),
                }
            )
    rebuilt_norm = kept_energy**0.5
    averaged_norm = total_energy**0.5
    norm_ratio = 0.0 if averaged_norm == 0 else rebuilt_norm / averaged_norm
    if abs(norm_ratio - 1.0) > NORM_TOLERANCE:
        raise SoupError(f"rebuilt delta norm is {norm_ratio:.3f} of the averaged one")
    for entry in sampled:
        gap = abs(entry["achieved_error"] - entry["predicted_error"])
        if gap > RECONSTRUCTION_TOLERANCE:
            raise SoupError(
                f"{entry['module']} rebuilds at {entry['achieved_error']:.2e} "
                f"against predicted {entry['predicted_error']:.2e}"
            )
    stats = {
        "modules": len(first_modules),
        "requested_rank": rank,
        "source_rank": int(first_config["r"]),
        "scale": scale,
        "averaged_frobenius": averaged_norm,
        "rebuilt_frobenius": rebuilt_norm,
        "norm_ratio": norm_ratio,
        "worst_module": worst_module,
        "worst_module_error": worst_error,
        "sampled_reconstruction": sampled,
        "dtype": str(next(iter(new_state.values())).dtype).replace("torch.", ""),
    }
    return new_state, stats, first_config


def _sampled_error(
    torch: Any,
    new_a: Any,
    new_b: Any,
    first_a: Any,
    first_b: Any,
    second_a: Any,
    second_b: Any,
    scale: float,
) -> float:
    expected = (
        0.5
        * scale
        * (
            first_b.to(torch.float32) @ first_a.to(torch.float32)
            + second_b.to(torch.float32) @ second_a.to(torch.float32)
        )
    )
    return _relative_delta_error(new_a, new_b, expected)


def soup_config(source: dict[str, Any], rank: int) -> dict[str, Any]:
    config = dict(source)
    config["r"] = rank
    config["lora_alpha"] = rank
    config["rank_pattern"] = {}
    config["alpha_pattern"] = {}
    config["inference_mode"] = True
    return config


def write_adapter(
    out_dir: Path,
    state: dict[str, Any],
    config: dict[str, Any],
    source_dir: Path,
    meta: dict[str, Any],
) -> dict[str, Any]:
    from safetensors.torch import save_file

    out_dir.mkdir(parents=True, exist_ok=False)
    save_file(state, str(out_dir / WEIGHTS_NAME))
    (out_dir / CONFIG_NAME).write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    copied = []
    for name in COPIED_FILES:
        source_file = source_dir / name
        if source_file.is_file():
            shutil.copy2(source_file, out_dir / name)
            copied.append(name)
    weights = out_dir / WEIGHTS_NAME
    record = dict(meta)
    record["out"] = str(out_dir)
    record["weights_bytes"] = weights.stat().st_size
    record["weights_sha256"] = sha256_of(weights)
    record["copied_files"] = copied
    (out_dir / META_NAME).write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return record


def self_check() -> dict[str, Any]:
    """Prove a duplicated delta rebuilds exactly and an averaged one is Eckart-Young optimal."""
    import torch

    torch.manual_seed(0)
    in_features, out_features, rank, target = 96, 64, 8, 4
    first_a = torch.randn(rank, in_features)
    first_b = torch.randn(out_features, rank)
    new_a, new_b, _, _ = soup_module(first_a, first_b, first_a, first_b, 1.0, rank)
    single = _relative_delta_error(new_a, new_b, first_b @ first_a)
    second_a = torch.randn(rank, in_features)
    second_b = torch.randn(out_features, rank)
    new_a, new_b, singular, predicted = soup_module(
        first_a, first_b, second_a, second_b, 1.0, target
    )
    expected = 0.5 * (first_b @ first_a + second_b @ second_a)
    achieved = _relative_delta_error(new_a, new_b, expected)
    gap = abs(achieved - predicted)
    if single > RECONSTRUCTION_TOLERANCE or gap > RECONSTRUCTION_TOLERANCE:
        raise SoupError(
            f"self-check failed: single {single:.2e}, achieved {achieved:.2e} "
            f"against predicted {predicted:.2e}"
        )
    return {
        "single_delta_error": single,
        "predicted_truncation_error": predicted,
        "achieved_truncation_error": achieved,
        "gap": gap,
        "singular_values": int(singular.numel()),
        "kept": target,
    }


def plan(first: Path, second: Path, rank: int) -> dict[str, Any]:
    first_config = read_config(first)
    second_config = read_config(second)
    problems = identity_problems(first_config, second_config)
    return {
        "a": str(first),
        "b": str(second),
        "rank": rank,
        "source_rank": first_config.get("r"),
        "scale": adapter_scale(first_config),
        "averageable": problems == [],
        "problems": problems,
        "base_model": first_config.get("base_model_name_or_path"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", type=Path, help="first adapter directory")
    parser.add_argument("--b", type=Path, help="second adapter directory")
    parser.add_argument("--out", type=Path, help="new adapter directory (must not exist)")
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--self-check", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.self_check:
            report = {"stage": "self-check", **self_check()}
        else:
            if args.a is None or args.b is None:
                raise SoupError("--a and --b are required")
            report = {"stage": "plan", **plan(args.a, args.b, args.rank)}
            if report["averageable"] and not args.dry_run:
                if args.out is None:
                    raise SoupError("--out is required unless --dry-run")
                if args.out.exists():
                    raise SoupError(f"{args.out} already exists; refusing to overwrite")
                state, stats, config = soup(args.a, args.b, args.rank)
                meta = {
                    "stage": "soup",
                    "a": str(args.a),
                    "b": str(args.b),
                    "a_weights_sha256": sha256_of(args.a / WEIGHTS_NAME),
                    "b_weights_sha256": sha256_of(args.b / WEIGHTS_NAME),
                    "stats": stats,
                }
                soup_config_value = soup_config(config, args.rank)
                record = write_adapter(args.out, state, soup_config_value, args.a, meta)
                report = {"stage": "soup", "plan": report, "stats": stats, **record}
    except SoupError as error:
        print(f"soup: {error}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(
            f"soup {report.get('stage')}: rank {report.get('rank', '-')} "
            f"modules {report.get('stats', {}).get('modules', '-')}"
        )
    return 0 if report.get("averageable", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
