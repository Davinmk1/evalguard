"""Cryptographic held-out dataset sealing and evaluator-boundary enforcement.

Provides per-row canonical SHA-256 + binary Merkle-tree root sealing to detect
1-byte tampering, row deletion, row insertion, and row reordering, plus a PR
diff guard separating evaluation harnesses from candidate code/prompts.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

_LEAF_PREFIX = b"\x00"
_NODE_PREFIX = b"\x01"
_EMPTY_MERKLE_ROOT = hashlib.sha256(b"evalguard:empty-merkle-tree").hexdigest()


class SealManifest(BaseModel):
    """Cryptographic seal manifest for a held-out evaluation dataset."""

    version: str = "1.0"
    dataset_name: str
    format: Literal["lines", "json_array"]
    row_count: int = Field(ge=0)
    file_sha256: str
    merkle_root: str
    row_hashes: list[str]
    created_at_utc: str

    def to_json_file(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return out

    @classmethod
    def from_json_file(cls, path: str | Path) -> SealManifest:
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))


class SealVerificationResult(BaseModel):
    """Diagnostics produced by verifying a dataset against its SealManifest."""

    valid: bool
    merkle_root_match: bool
    file_sha256_match: bool
    expected_row_count: int = Field(ge=0)
    actual_row_count: int = Field(ge=0)
    tampered_rows: list[int]
    reordered: bool
    deleted_rows: int = Field(ge=0)
    added_rows: int = Field(ge=0)
    reasons: list[str]


class BoundaryCheckResult(BaseModel):
    """Result of checking whether a diff crosses the eval/candidate boundary."""

    passed: bool
    eval_files_touched: list[str]
    candidate_files_touched: list[str]
    overlap_files: list[str]
    reason: str


def _leaf_hash(row_bytes: bytes) -> str:
    return hashlib.sha256(_LEAF_PREFIX + row_bytes).hexdigest()


def compute_merkle_root(row_hashes: Sequence[str]) -> str:
    """Compute an order-sensitive domain-separated SHA-256 binary Merkle root."""
    if not row_hashes:
        return _EMPTY_MERKLE_ROOT

    level = [bytes.fromhex(h) for h in row_hashes]
    while len(level) > 1:
        next_level: list[bytes] = []
        for i in range(0, len(level), 2):
            if i + 1 < len(level):
                digest = hashlib.sha256(_NODE_PREFIX + level[i] + level[i + 1]).digest()
                next_level.append(digest)
            else:
                # Promote odd node without duplicating to avoid second-preimage ambiguity.
                next_level.append(level[i])
        level = next_level
    return level[0].hex()


def _extract_rows(
    raw_bytes: bytes, suffix: str
) -> tuple[Literal["lines", "json_array"], list[bytes]]:
    if suffix.lower() == ".json":
        parsed = json.loads(raw_bytes.decode("utf-8"))
        if isinstance(parsed, list):
            rows = [
                json.dumps(item, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
                    "utf-8"
                )
                for item in parsed
            ]
            return "json_array", rows

    # Physical line splitting preserves exact per-row bytes so even 1-byte whitespace edits fail.
    lines = raw_bytes.splitlines(keepends=False)
    return "lines", lines


def seal_dataset(path: str | Path) -> SealManifest:
    """Create a cryptographic SealManifest for a held-out evaluation dataset."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    raw_bytes = file_path.read_bytes()
    file_sha = hashlib.sha256(raw_bytes).hexdigest()
    fmt, rows = _extract_rows(raw_bytes, file_path.suffix)
    row_hashes = [_leaf_hash(row) for row in rows]
    root = compute_merkle_root(row_hashes)

    return SealManifest(
        dataset_name=file_path.name,
        format=fmt,
        row_count=len(row_hashes),
        file_sha256=file_sha,
        merkle_root=root,
        row_hashes=row_hashes,
        created_at_utc=datetime.now(UTC).isoformat(),
    )


def verify_seal(path: str | Path, manifest: SealManifest) -> SealVerificationResult:
    """Verify a dataset file against a previously generated SealManifest."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    raw_bytes = file_path.read_bytes()
    actual_file_sha = hashlib.sha256(raw_bytes).hexdigest()
    file_match = actual_file_sha == manifest.file_sha256

    reasons: list[str] = []
    try:
        actual_fmt, rows = _extract_rows(raw_bytes, file_path.suffix)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        reasons.append(f"Failed to parse dataset: {exc}")
        return SealVerificationResult(
            valid=False,
            merkle_root_match=False,
            file_sha256_match=file_match,
            expected_row_count=manifest.row_count,
            actual_row_count=0,
            tampered_rows=[],
            reordered=False,
            deleted_rows=manifest.row_count,
            added_rows=0,
            reasons=reasons,
        )

    actual_hashes = [_leaf_hash(row) for row in rows]
    actual_root = compute_merkle_root(actual_hashes)
    merkle_match = actual_root == manifest.merkle_root

    expected_hashes = manifest.row_hashes
    expected_n = manifest.row_count
    actual_n = len(actual_hashes)

    deleted_rows = max(0, expected_n - actual_n)
    added_rows = max(0, actual_n - expected_n)

    min_len = min(expected_n, actual_n)
    tampered_rows = [
        i for i in range(min_len) if actual_hashes[i] != expected_hashes[i]
    ]
    reordered = (
        expected_n == actual_n
        and len(tampered_rows) > 0
        and Counter(actual_hashes) == Counter(expected_hashes)
    )

    if actual_fmt != manifest.format:
        reasons.append(f"Dataset format changed: expected {manifest.format}, got {actual_fmt}.")
    if deleted_rows > 0:
        reasons.append(f"Row deletion detected: missing {deleted_rows} row(s).")
    if added_rows > 0:
        reasons.append(f"Row insertion detected: {added_rows} extra row(s).")
    if reordered:
        reasons.append(f"Row reordering detected across {len(tampered_rows)} position(s).")
    elif tampered_rows:
        reasons.append(f"Row content tampered at index/indices: {tampered_rows[:10]}.")
    if not merkle_match:
        reasons.append("Merkle root digest mismatch.")
    if not file_match:
        reasons.append("Raw file SHA-256 mismatch (byte-level modification detected).")

    valid = (
        file_match
        and merkle_match
        and actual_fmt == manifest.format
        and expected_n == actual_n
        and not tampered_rows
    )

    return SealVerificationResult(
        valid=valid,
        merkle_root_match=merkle_match,
        file_sha256_match=file_match,
        expected_row_count=expected_n,
        actual_row_count=actual_n,
        tampered_rows=tampered_rows,
        reordered=reordered,
        deleted_rows=deleted_rows,
        added_rows=added_rows,
        reasons=reasons,
    )


def _normalize_rel_path(path: str) -> str:
    norm = path.strip().replace("\\", "/")
    while norm.startswith("./"):
        norm = norm[2:]
    return norm.lstrip("/")


def _glob_to_regex(pattern: str) -> re.Pattern[str]:
    """Translate a POSIX glob (including recursive '**') into an anchored regex."""
    pat = _normalize_rel_path(pattern)
    i = 0
    n = len(pat)
    out: list[str] = ["^"]
    while i < n:
        c = pat[i]
        if c == "*":
            if i + 1 < n and pat[i + 1] == "*":
                if i + 2 < n and pat[i + 2] == "/":
                    out.append("(?:.*/)?")
                    i += 3
                else:
                    out.append(".*")
                    i += 2
            else:
                out.append("[^/]*")
                i += 1
        elif c == "?":
            out.append("[^/]")
            i += 1
        elif c == "[":
            j = i + 1
            if j < n and pat[j] in ("!", "^"):
                j += 1
            if j < n and pat[j] == "]":
                j += 1
            while j < n and pat[j] != "]":
                j += 1
            if j >= n:
                out.append(re.escape(c))
                i += 1
            else:
                content = pat[i + 1 : j].replace("\\", "\\\\")
                if content.startswith("!"):
                    content = "^" + content[1:]
                out.append(f"[{content}]")
                i = j + 1
        else:
            out.append(re.escape(c))
            i += 1
    out.append("$")
    return re.compile("".join(out))


def _matches_any(path: str, compiled: Sequence[re.Pattern[str]]) -> bool:
    return any(rx.match(path) is not None for rx in compiled)


def check_boundary_diff(
    changed_files: Sequence[str],
    eval_globs: Sequence[str],
    candidate_globs: Sequence[str],
) -> BoundaryCheckResult:
    """Enforce strict PR separation between evaluation harnesses and candidate code.

    Fails if any changed file touches the evaluation surface while another (or
    the same) changed file touches the candidate model/prompt/agent surface.
    """
    if not eval_globs or not candidate_globs:
        raise ValueError("Both eval_globs and candidate_globs must be non-empty.")

    eval_rx = [_glob_to_regex(g) for g in eval_globs]
    cand_rx = [_glob_to_regex(g) for g in candidate_globs]

    normalized = [_normalize_rel_path(f) for f in changed_files if f.strip()]
    eval_touched = sorted({f for f in normalized if _matches_any(f, eval_rx)})
    cand_touched = sorted({f for f in normalized if _matches_any(f, cand_rx)})
    overlap = sorted(set(eval_touched) & set(cand_touched))

    if eval_touched and cand_touched:
        reason = (
            "Boundary violation: change modifies both evaluation files "
            f"({len(eval_touched)}) and candidate files ({len(cand_touched)}) in the same diff."
        )
        return BoundaryCheckResult(
            passed=False,
            eval_files_touched=eval_touched,
            candidate_files_touched=cand_touched,
            overlap_files=overlap,
            reason=reason,
        )

    if eval_touched:
        reason = f"OK: evaluation-only change ({len(eval_touched)} file(s))."
    elif cand_touched:
        reason = f"OK: candidate-only change ({len(cand_touched)} file(s))."
    else:
        reason = "OK: change touches neither evaluation nor candidate surfaces."

    return BoundaryCheckResult(
        passed=True,
        eval_files_touched=eval_touched,
        candidate_files_touched=cand_touched,
        overlap_files=overlap,
        reason=reason,
    )
