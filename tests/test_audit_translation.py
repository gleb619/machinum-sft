"""Offline tests for scripts/audit_translation.py: source/target line alignment.

A translated chapter that ends without the source's trailing newline must audit clean;
a body line that came back blank must fail.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

AUDIT = Path(__file__).resolve().parents[1] / "scripts" / "audit_translation.py"

SOURCE_1 = "# One\n\nAlpha line.\nBeta line.\n"
TARGET_1 = "# Один\n\nАльфа строка.\nБета строка."
SOURCE_2 = "# Two\n\nGamma line.\nDelta line.\n"
TARGET_2 = "# Два\n\nГамма строка.\nДельта строка."


def book(tmp_path: Path) -> tuple[Path, Path]:
    src = tmp_path / "en"
    dst = tmp_path / "ru"
    src.mkdir()
    dst.mkdir()
    (src / "chapter1.md").write_text(SOURCE_1, encoding="utf-8")
    (dst / "chapter1.md").write_text(TARGET_1, encoding="utf-8")
    (src / "chapter2.md").write_text(SOURCE_2, encoding="utf-8")
    (dst / "chapter2.md").write_text(TARGET_2, encoding="utf-8")
    return src, dst


def audit(src: Path, dst: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(AUDIT), "--src", str(src), "--dst", str(dst)],
        capture_output=True,
        text=True,
    )


def test_missing_trailing_newline_is_not_a_blank_line(tmp_path: Path) -> None:
    src, dst = book(tmp_path)
    result = audit(src, dst)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "parity failures : 0" in result.stdout
    assert "empty lines     : 0" in result.stdout


def test_blank_line_where_source_has_text_fails(tmp_path: Path) -> None:
    src, dst = book(tmp_path)
    (dst / "chapter1.md").write_text("# Один\n\nАльфа строка.\n", encoding="utf-8")
    result = audit(src, dst)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "parity failures : 1" in result.stdout
    assert "empty lines     : 1" in result.stdout
