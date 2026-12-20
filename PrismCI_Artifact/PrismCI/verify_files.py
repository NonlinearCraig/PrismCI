#!/usr/bin/env python3
"""Standalone SHA-256 archive integrity verifier (Python 3.10+ stdlib only).

Expected layout:
- Placed at the archive root alongside ``SHA256SUMS``.
- Each line of ``SHA256SUMS`` has the format:
  ``<64 lowercase hex chars>  <forward-slash relative path>``

Checks performed:
- Strict manifest line format validation.
- Regular-path validation and archive-root containment (rejects absolute paths,
  drive prefixes, backslashes, ``.``/``..`` segments, symlinks, and non-regular
  files).
- Duplicate manifest entries.
- Missing files and streaming block-wise SHA-256 verification.
- Unexpected files in the archive tree, excluding ``SHA256SUMS`` at root,
  ``__pycache__`` directories, ``.pyc`` files, and ``generated/`` at root.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import stat
import sys
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath, PureWindowsPath

DEFAULT_BLOCK_SIZE = 65536
MANIFEST_NAME = "SHA256SUMS"
LINE_RE = re.compile(r"^([0-9a-f]{64})  (.+)$", re.ASCII)


@dataclass
class VerificationResult:
    """Aggregated outcome of verifying an archive against its manifest."""

    total_manifest_entries: int = 0
    verified_count: int = 0
    format_errors: list[str] = field(default_factory=list)
    path_errors: list[str] = field(default_factory=list)
    duplicates: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    mismatched: list[tuple[str, str, str]] = field(default_factory=list)
    unexpected: list[str] = field(default_factory=list)
    io_errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not (
            self.format_errors
            or self.path_errors
            or self.duplicates
            or self.missing
            or self.mismatched
            or self.unexpected
            or self.io_errors
        )


def validate_relative_posix_path(rel_path: str) -> tuple[tuple[str, ...] | None, str | None]:
    """Validate a manifest relative POSIX path string.

    Returns ``(parts, None)`` when valid, or ``(None, reason)`` when invalid.
    """
    if not rel_path:
        return None, "empty path"
    if "\x00" in rel_path or "\r" in rel_path or "\n" in rel_path:
        return None, "control character in path"
    if "\\" in rel_path:
        return None, "backslash not allowed in path"
    if rel_path.startswith("/") or rel_path.endswith("/"):
        return None, "leading or trailing slash not allowed"
    if "//" in rel_path:
        return None, "empty path segment"

    if PurePosixPath(rel_path).is_absolute():
        return None, "absolute POSIX path not allowed"

    win_path = PureWindowsPath(rel_path)
    if win_path.is_absolute() or win_path.drive or win_path.root:
        return None, "drive or rooted path not allowed"

    parts = tuple(rel_path.split("/"))
    for part in parts:
        if part in ("", ".", ".."):
            return None, f"disallowed path segment {part!r}"

    return parts, None


def check_regular_contained_file(
    root_resolved: Path, parts: tuple[str, ...]
) -> tuple[Path | None, str | None, bool]:
    """Verify containment and regular-file status for ``parts`` under ``root_resolved``.

    Returns ``(target_path, error_message, is_missing)``.
    Walks each path segment with ``os.lstat`` to reject symlinks anywhere in the
    path and confirms the resolved path stays inside ``root_resolved``.
    """
    current = root_resolved
    for index, part in enumerate(parts):
        current = current / part
        is_last = index == len(parts) - 1
        try:
            st = os.lstat(current)
        except FileNotFoundError:
            return None, None, True
        except NotADirectoryError:
            return None, "parent path component is not a directory", False
        except OSError as exc:
            return None, f"cannot stat path ({exc.strerror or exc})", False

        if stat.S_ISLNK(st.st_mode):
            return None, "symbolic link not allowed", False

        if is_last:
            if not stat.S_ISREG(st.st_mode):
                return None, "not a regular file", False
        else:
            if not stat.S_ISDIR(st.st_mode):
                return None, "parent path component is not a directory", False

    try:
        resolved = current.resolve(strict=True)
    except OSError as exc:
        return None, f"cannot resolve path ({exc.strerror or exc})", False

    if not resolved.is_relative_to(root_resolved):
        return None, "path escapes archive root", False

    return current, None, False


def sha256_file(path: Path, block_size: int = DEFAULT_BLOCK_SIZE) -> str:
    """Compute lowercase SHA-256 hex digest of ``path`` by streaming in blocks."""
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(block_size):
            digest.update(chunk)
    return digest.hexdigest()


def _read_manifest_lines(sums_path: Path) -> list[str]:
    """Read manifest lines preserving exact spacing while handling LF/CRLF."""
    with sums_path.open("r", encoding="utf-8", newline="") as fh:
        content = fh.read()
    if not content:
        return []
    raw_lines = content.split("\n")
    if raw_lines and raw_lines[-1] == "":
        raw_lines.pop()
    return [line[:-1] if line.endswith("\r") else line for line in raw_lines]


def _scan_unexpected(
    root_resolved: Path,
    expected_paths: set[str],
    excluded_rel_paths: set[str],
) -> tuple[list[str], list[str]]:
    """Walk archive root without following symlinks and collect unexpected entries."""
    unexpected: list[str] = []
    io_errors: list[str] = []

    def walk_dir(current_dir: Path, rel_parts: tuple[str, ...]) -> None:
        try:
            entries = sorted(os.scandir(current_dir), key=lambda e: e.name)
        except OSError as exc:
            rel_display = "/".join(rel_parts) or "."
            io_errors.append(f"{rel_display}: cannot list directory ({exc.strerror or exc})")
            return

        for entry in entries:
            name = entry.name
            child_parts = (*rel_parts, name)
            rel_posix = "/".join(child_parts)

            try:
                is_symlink = entry.is_symlink()
                is_dir = not is_symlink and entry.is_dir(follow_symlinks=False)
                is_file = not is_symlink and entry.is_file(follow_symlinks=False)
            except OSError as exc:
                io_errors.append(f"{rel_posix}: cannot inspect entry ({exc.strerror or exc})")
                continue

            # Excluded directories: __pycache__ anywhere, generated/ at root only.
            if is_dir:
                if name == "__pycache__":
                    continue
                if not rel_parts and name == "generated":
                    continue
                walk_dir(Path(entry.path), child_parts)
                continue

            # Excluded regular files: SHA256SUMS at root (or active manifest), and any .pyc file.
            if is_file:
                if rel_posix in excluded_rel_paths:
                    continue
                if name.endswith(".pyc"):
                    continue
                if rel_posix not in expected_paths:
                    unexpected.append(rel_posix)
                continue

            # Symlinks and special non-regular entries are unexpected unless
            # already listed in the manifest (where they fail regular-file checks).
            if rel_posix not in expected_paths:
                unexpected.append(rel_posix)

    walk_dir(root_resolved, ())
    unexpected.sort()
    return unexpected, io_errors


def verify_archive(
    root: Path,
    sums_path: Path | None = None,
    block_size: int = DEFAULT_BLOCK_SIZE,
) -> VerificationResult:
    """Verify all files in ``root`` against ``sums_path`` (default ``root / SHA256SUMS``)."""
    if block_size <= 0:
        raise ValueError("block_size must be positive")

    result = VerificationResult()
    root_resolved = root.resolve()
    if not root_resolved.is_dir():
        result.io_errors.append("archive root does not exist or is not a directory")
        return result

    manifest = sums_path if sums_path is not None else (root_resolved / MANIFEST_NAME)
    try:
        manifest_stat = os.lstat(manifest)
    except FileNotFoundError:
        result.missing.append(MANIFEST_NAME if sums_path is None else manifest.name)
        return result
    except OSError as exc:
        result.io_errors.append(f"cannot stat manifest ({exc.strerror or exc})")
        return result

    if stat.S_ISLNK(manifest_stat.st_mode) or not stat.S_ISREG(manifest_stat.st_mode):
        result.path_errors.append(f"{manifest.name}: manifest must be a regular file")
        return result

    try:
        lines = _read_manifest_lines(manifest)
    except UnicodeDecodeError as exc:
        result.format_errors.append(f"{manifest.name}: invalid UTF-8 ({exc.reason})")
        return result
    except OSError as exc:
        result.io_errors.append(f"{manifest.name}: cannot read manifest ({exc.strerror or exc})")
        return result

    seen_paths: dict[str, int] = {}
    parsed_entries: list[tuple[str, tuple[str, ...], str]] = []

    for lineno, line in enumerate(lines, start=1):
        match = LINE_RE.fullmatch(line)
        if match is None:
            result.format_errors.append(
                f"line {lineno}: expected 64 lowercase hex, two spaces, and relative path"
            )
            continue

        expected_hash, rel_path = match.group(1), match.group(2)
        parts, path_err = validate_relative_posix_path(rel_path)
        if path_err is not None or parts is None:
            result.path_errors.append(f"line {lineno}: {rel_path!r} ({path_err})")
            continue

        if rel_path in seen_paths:
            result.duplicates.append(
                f"{rel_path} (lines {seen_paths[rel_path]} and {lineno})"
            )
            continue

        seen_paths[rel_path] = lineno
        parsed_entries.append((rel_path, parts, expected_hash))

    result.total_manifest_entries = len(parsed_entries)

    for rel_path, parts, expected_hash in parsed_entries:
        target, err, is_missing = check_regular_contained_file(root_resolved, parts)
        if is_missing:
            result.missing.append(rel_path)
            continue
        if err is not None or target is None:
            result.path_errors.append(f"{rel_path}: {err}")
            continue

        try:
            actual_hash = sha256_file(target, block_size=block_size)
        except OSError as exc:
            result.io_errors.append(f"{rel_path}: cannot read file ({exc.strerror or exc})")
            continue

        if actual_hash != expected_hash:
            result.mismatched.append((rel_path, expected_hash, actual_hash))
        else:
            result.verified_count += 1

    excluded_rel_paths = {MANIFEST_NAME}
    try:
        manifest_resolved = manifest.resolve(strict=True)
        if manifest_resolved.is_relative_to(root_resolved):
            excluded_rel_paths.add(manifest_resolved.relative_to(root_resolved).as_posix())
    except OSError:
        pass

    unexpected, scan_errors = _scan_unexpected(
        root_resolved, set(seen_paths), excluded_rel_paths
    )
    result.unexpected.extend(unexpected)
    result.io_errors.extend(scan_errors)
    return result


def format_report(result: VerificationResult) -> str:
    """Format a concise human-readable verification report."""
    lines: list[str] = []

    def add_section(title: str, items: list[str]) -> None:
        if items:
            lines.append(f"{title} ({len(items)}):")
            for item in items:
                lines.append(f"  - {item}")

    add_section("Format errors", result.format_errors)
    add_section("Path errors", result.path_errors)
    add_section("Duplicate paths", result.duplicates)
    add_section("Missing files", result.missing)
    if result.mismatched:
        lines.append(f"Hash mismatches ({len(result.mismatched)}):")
        for rel_path, expected, actual in result.mismatched:
            lines.append(f"  - {rel_path}: expected {expected}, got {actual}")
    add_section("Unexpected files", result.unexpected)
    add_section("I/O errors", result.io_errors)

    if result.ok:
        lines.append(f"OK: verified {result.verified_count} file(s).")
    else:
        lines.append(
            f"FAILED: verified {result.verified_count}/{result.total_manifest_entries} file(s)."
        )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verify archive file integrity against SHA256SUMS."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Archive root directory (default: directory containing this script).",
    )
    parser.add_argument(
        "--sums",
        type=Path,
        default=None,
        help="Path to SHA256SUMS manifest (default: <root>/SHA256SUMS).",
    )
    parser.add_argument(
        "--block-size",
        type=int,
        default=DEFAULT_BLOCK_SIZE,
        help=f"Streaming read block size in bytes (default: {DEFAULT_BLOCK_SIZE}).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.block_size <= 0:
        print("Error: --block-size must be a positive integer.", file=sys.stderr)
        return 2

    root = args.root if args.root is not None else Path(__file__).resolve().parent
    result = verify_archive(root=root, sums_path=args.sums, block_size=args.block_size)
    print(format_report(result))
    return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
