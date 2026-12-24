"""Verification tests for evalguard.sealing and CLI integration."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evalguard.cli import main as cli_main
from evalguard.sealing import (
    SealManifest,
    check_boundary_diff,
    seal_dataset,
    verify_seal,
)


def _write_sample_jsonl(path: Path) -> None:
    rows = [
        {"id": f"task-{i}", "prompt": f"Solve problem {i}", "answer": i * 2}
        for i in range(10)
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_seal_and_verify_clean_roundtrip(tmp_path: Path) -> None:
    ds = tmp_path / "heldout.jsonl"
    _write_sample_jsonl(ds)

    manifest = seal_dataset(ds)
    assert manifest.row_count == 10
    assert len(manifest.row_hashes) == 10
    assert manifest.format == "lines"

    manifest_path = manifest.to_json_file(tmp_path / "heldout.seal.json")
    loaded = SealManifest.from_json_file(manifest_path)
    result = verify_seal(ds, loaded)
    assert result.valid is True
    assert result.merkle_root_match is True
    assert result.file_sha256_match is True
    assert result.tampered_rows == []
    assert result.reordered is False
    assert result.deleted_rows == 0
    assert result.added_rows == 0


def test_seal_detects_single_byte_tamper_deletion_insertion_and_reordering(tmp_path: Path) -> None:
    ds = tmp_path / "heldout.jsonl"
    _write_sample_jsonl(ds)
    manifest = seal_dataset(ds)
    original_lines = ds.read_text(encoding="utf-8").splitlines()

    # 1. Single-byte tamper in row 4.
    tampered = list(original_lines)
    tampered[4] = tampered[4].replace('"answer": 8', '"answer": 9')
    ds.write_text("\n".join(tampered) + "\n", encoding="utf-8")
    res_tamper = verify_seal(ds, manifest)
    assert res_tamper.valid is False
    assert res_tamper.merkle_root_match is False
    assert res_tamper.file_sha256_match is False
    assert res_tamper.tampered_rows == [4]
    assert res_tamper.reordered is False

    # 2. Trailing single-space 1-byte tamper in row 0.
    ws_tampered = list(original_lines)
    ws_tampered[0] = ws_tampered[0] + " "
    ds.write_text("\n".join(ws_tampered) + "\n", encoding="utf-8")
    res_ws = verify_seal(ds, manifest)
    assert res_ws.valid is False
    assert res_ws.tampered_rows == [0]

    # 3. Row deletion.
    deleted = original_lines[:7] + original_lines[8:]
    ds.write_text("\n".join(deleted) + "\n", encoding="utf-8")
    res_del = verify_seal(ds, manifest)
    assert res_del.valid is False
    assert res_del.deleted_rows == 1
    assert res_del.merkle_root_match is False

    # 4. Row insertion.
    inserted = [*original_lines, '{"id": "task-99", "prompt": "extra", "answer": 0}']
    ds.write_text("\n".join(inserted) + "\n", encoding="utf-8")
    res_ins = verify_seal(ds, manifest)
    assert res_ins.valid is False
    assert res_ins.added_rows == 1

    # 5. Row reordering (swap row 2 and row 7).
    reordered = list(original_lines)
    reordered[2], reordered[7] = reordered[7], reordered[2]
    ds.write_text("\n".join(reordered) + "\n", encoding="utf-8")
    res_reord = verify_seal(ds, manifest)
    assert res_reord.valid is False
    assert res_reord.reordered is True
    assert res_reord.tampered_rows == [2, 7]
    assert res_reord.merkle_root_match is False


def test_seal_json_array_dataset(tmp_path: Path) -> None:
    ds = tmp_path / "heldout.json"
    rows = [{"id": 1, "q": "a"}, {"id": 2, "q": "b"}, {"id": 3, "q": "c"}]
    ds.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    manifest = seal_dataset(ds)
    assert manifest.format == "json_array"
    assert manifest.row_count == 3
    assert verify_seal(ds, manifest).valid is True

    rows[0], rows[2] = rows[2], rows[0]
    ds.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    res = verify_seal(ds, manifest)
    assert res.valid is False
    assert res.reordered is True


def test_boundary_guard_blocks_mixed_prs_and_allows_separated_prs() -> None:
    eval_globs = ["eval/**", "judges/*.py", "datasets/heldout/**"]
    cand_globs = ["src/agent/**", "prompts/**"]

    res_cand = check_boundary_diff(
        ["src/agent/solver.py", "prompts/system.txt", "README.md"],
        eval_globs,
        cand_globs,
    )
    assert res_cand.passed is True
    assert res_cand.eval_files_touched == []
    assert len(res_cand.candidate_files_touched) == 2

    res_eval = check_boundary_diff(
        ["eval/harness.py", "judges/llm_grader.py"],
        eval_globs,
        cand_globs,
    )
    assert res_eval.passed is True
    assert len(res_eval.eval_files_touched) == 2
    assert res_eval.candidate_files_touched == []

    # Mixed PR with Windows path separators must be blocked.
    res_mixed = check_boundary_diff(
        [r"eval\metrics\scorer.py", r"src\agent\planner.py"],
        eval_globs,
        cand_globs,
    )
    assert res_mixed.passed is False
    assert res_mixed.eval_files_touched == ["eval/metrics/scorer.py"]
    assert res_mixed.candidate_files_touched == ["src/agent/planner.py"]

    with pytest.raises(ValueError):
        check_boundary_diff(["a.py"], [], ["b.py"])


def test_cli_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ds = tmp_path / "bench.jsonl"
    manifest_file = tmp_path / "bench.seal.json"
    _write_sample_jsonl(ds)

    assert cli_main(["seal", str(ds), "-o", str(manifest_file)]) == 0
    assert manifest_file.is_file()
    capsys.readouterr()

    assert cli_main(["verify", str(ds), "-m", str(manifest_file)]) == 0
    capsys.readouterr()

    # Tamper and confirm CLI exits 1.
    ds.write_text(ds.read_text(encoding="utf-8") + '{"id": "injected"}\n', encoding="utf-8")
    assert cli_main(["verify", str(ds), "-m", str(manifest_file)]) == 1
    capsys.readouterr()

    # Boundary-check CLI pass and fail.
    assert (
        cli_main(
            [
                "boundary-check",
                "--changed",
                "src/model.py",
                "--eval-glob",
                "eval/**",
                "--candidate-glob",
                "src/**",
            ]
        )
        == 0
    )
    assert (
        cli_main(
            [
                "boundary-check",
                "--changed",
                "src/model.py",
                "eval/judge.py",
                "--eval-glob",
                "eval/**",
                "--candidate-glob",
                "src/**",
            ]
        )
        == 1
    )

    # Contamination CLI audit with --fail-on-leak.
    train_p = tmp_path / "train.jsonl"
    eval_p = tmp_path / "eval.jsonl"
    train_code = (
        "def f(a, b):\n    total = 0\n    for x in range(a, b):\n"
        "        total += x * x\n    return total\n"
    )
    eval_code = (
        "def g(lo, hi):\n    acc = 0\n    for v in range(lo, hi):\n"
        "        acc += v * v\n    return acc\n"
    )
    train_p.write_text(json.dumps({"id": "t0", "code": train_code}) + "\n", encoding="utf-8")
    eval_p.write_text(json.dumps({"id": "e0", "code": eval_code}) + "\n", encoding="utf-8")
    assert (
        cli_main(
            [
                "audit-contamination",
                "--train",
                str(train_p),
                "--eval",
                str(eval_p),
                "--fail-on-leak",
            ]
        )
        == 1
    )
