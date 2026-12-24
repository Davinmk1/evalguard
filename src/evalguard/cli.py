"""Command-line interface for evalguard."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from evalguard.contamination import ContaminationAuditor
from evalguard.sealing import SealManifest, check_boundary_diff, seal_dataset, verify_seal


def _load_corpus(path: Path, text_field: str | None) -> tuple[list[str], list[str]]:
    """Load documents from a JSONL file, JSON array, plain-text file, or directory."""
    if path.is_dir():
        docs: list[str] = []
        ids: list[str] = []
        for child in sorted(p for p in path.rglob("*") if p.is_file()):
            docs.append(child.read_text(encoding="utf-8", errors="replace"))
            ids.append(str(child.relative_to(path)).replace("\\", "/"))
        return docs, ids

    if not path.is_file():
        raise FileNotFoundError(f"Corpus path not found: {path}")

    suffix = path.suffix.lower()
    if suffix in (".jsonl", ".ndjson"):
        docs = []
        ids = []
        for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
            if not line.strip():
                continue
            obj = json.loads(line)
            if isinstance(obj, dict):
                field = text_field or ("text" if "text" in obj else "code")
                if field not in obj:
                    raise KeyError(f"Field {field!r} missing at line {idx + 1} in {path}")
                docs.append(str(obj[field]))
                ids.append(str(obj.get("id", f"row-{idx}")))
            else:
                docs.append(str(obj))
                ids.append(f"row-{idx}")
        return docs, ids

    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError(f"Expected JSON list in {path}")
        docs = []
        ids = []
        for idx, item in enumerate(data):
            if isinstance(item, dict):
                field = text_field or ("text" if "text" in item else "code")
                docs.append(str(item[field]))
                ids.append(str(item.get("id", f"row-{idx}")))
            else:
                docs.append(str(item))
                ids.append(f"row-{idx}")
        return docs, ids

    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return lines, [f"line-{i}" for i in range(len(lines))]


def _cmd_seal(args: argparse.Namespace) -> int:
    manifest = seal_dataset(args.dataset)
    if args.output:
        manifest.to_json_file(args.output)
    print(manifest.model_dump_json(indent=2))
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    manifest = SealManifest.from_json_file(args.manifest)
    result = verify_seal(args.dataset, manifest)
    print(result.model_dump_json(indent=2))
    return 0 if result.valid else 1


def _cmd_audit_contamination(args: argparse.Namespace) -> int:
    train_docs, train_ids = _load_corpus(Path(args.train), args.text_field)
    eval_docs, eval_ids = _load_corpus(Path(args.eval), args.text_field)

    auditor = ContaminationAuditor(
        ngram_k=args.ngram,
        num_perm=args.num_perm,
        jaccard_threshold=args.threshold,
        ast_jaccard_threshold=args.ast_threshold,
        enable_ast=not args.no_ast,
    )
    report = auditor.audit(train_docs, eval_docs, train_ids=train_ids, eval_ids=eval_ids)
    print(report.model_dump_json(indent=2))
    if args.fail_on_leak and report.flagged_eval_count > 0:
        return 1
    return 0


def _cmd_boundary_check(args: argparse.Namespace) -> int:
    changed: list[str] = list(args.changed or [])
    if args.git_diff_base:
        proc = subprocess.run(
            ["git", "diff", "--name-only", f"{args.git_diff_base}...HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        changed.extend(line.strip() for line in proc.stdout.splitlines() if line.strip())

    result = check_boundary_diff(
        changed_files=changed,
        eval_globs=args.eval_glob,
        candidate_globs=args.candidate_glob,
    )
    print(result.model_dump_json(indent=2))
    return 0 if result.passed else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="evalguard",
        description="Statistically sound, contamination-resistant ML & LLM evaluation CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_seal = sub.add_parser("seal", help="Cryptographically seal a held-out evaluation dataset.")
    p_seal.add_argument("dataset", help="Path to evaluation dataset file.")
    p_seal.add_argument("-o", "--output", help="Optional output path for JSON seal manifest.")
    p_seal.set_defaults(func=_cmd_seal)

    p_verify = sub.add_parser("verify", help="Verify a dataset against its seal manifest.")
    p_verify.add_argument("dataset", help="Path to evaluation dataset file.")
    p_verify.add_argument("-m", "--manifest", required=True, help="Path to seal manifest JSON.")
    p_verify.set_defaults(func=_cmd_verify)

    p_audit = sub.add_parser(
        "audit-contamination",
        help="Audit an eval corpus against a training corpus for exact, MinHash, and AST leaks.",
    )
    p_audit.add_argument("--train", required=True, help="Path to training corpus file or dir.")
    p_audit.add_argument("--eval", required=True, help="Path to evaluation corpus file or dir.")
    p_audit.add_argument("--text-field", default=None, help="JSON/JSONL field containing content.")
    p_audit.add_argument("--ngram", type=int, default=5, help="Token shingle length k.")
    p_audit.add_argument("--num-perm", type=int, default=128, help="MinHash permutations.")
    p_audit.add_argument(
        "--threshold", type=float, default=0.5, help="Text n-gram Jaccard threshold."
    )
    p_audit.add_argument(
        "--ast-threshold", type=float, default=0.75, help="AST n-gram Jaccard threshold."
    )
    p_audit.add_argument("--no-ast", action="store_true", help="Disable Python AST normalization.")
    p_audit.add_argument(
        "--fail-on-leak",
        action="store_true",
        help="Exit with code 1 if any contamination is detected.",
    )
    p_audit.set_defaults(func=_cmd_audit_contamination)

    p_bound = sub.add_parser(
        "boundary-check",
        help="Verify that a diff does not mix evaluation harness and candidate changes.",
    )
    p_bound.add_argument(
        "--changed",
        nargs="*",
        default=[],
        help="Explicit list of changed repository paths.",
    )
    p_bound.add_argument(
        "--git-diff-base",
        default=None,
        help="Git base ref to read changed files via git diff --name-only <base>...HEAD.",
    )
    p_bound.add_argument(
        "--eval-glob",
        action="append",
        required=True,
        help="Glob pattern matching evaluation files (repeatable).",
    )
    p_bound.add_argument(
        "--candidate-glob",
        action="append",
        required=True,
        help="Glob pattern matching candidate model/prompt/code files (repeatable).",
    )
    p_bound.set_defaults(func=_cmd_boundary_check)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
