"""Train-vs-eval contamination and code-leakage auditing.

Combines four complementary detection layers:
1. Exact SHA-256 hash match.
2. Normalized whitespace/punctuation k-gram Jaccard similarity (default k=5).
3. Vectorized MinHash (default 128 permutations) with LSH banding for fast corpus scanning.
4. Python AST structural normalization (strips comments/docstrings/annotations and
   alpha-renames user identifiers) to detect renamed-variable code contamination.
"""

from __future__ import annotations

import ast
import builtins
import hashlib
import re
import time
from collections import defaultdict
from collections.abc import Sequence
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

_MINHASH_PRIME: int = 4294967291  # Largest prime < 2^32; safe in uint64 arithmetic.
_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_BUILTIN_NAMES: frozenset[str] = frozenset(dir(builtins)) | frozenset(
    {"self", "cls", "True", "False", "None"}
)


class ContaminationMatch(BaseModel):
    """Single detected leakage match between an eval item and a training item."""

    eval_index: int = Field(ge=0)
    train_index: int = Field(ge=0)
    eval_id: str | None = None
    train_id: str | None = None
    match_type: Literal[
        "exact_hash",
        "ast_exact",
        "ngram_jaccard",
        "minhash_near_dup",
        "ast_near_dup",
    ]
    similarity: float = Field(ge=0.0, le=1.0)


class ContaminationReport(BaseModel):
    """Summary of a train-vs-eval contamination audit."""

    total_train: int = Field(ge=0)
    total_eval: int = Field(ge=0)
    flagged_eval_count: int = Field(ge=0)
    contamination_rate: float = Field(ge=0.0, le=1.0)
    matches: list[ContaminationMatch]
    elapsed_seconds: float = Field(ge=0.0)
    docs_per_second: float = Field(ge=0.0)


def exact_hash(text: str) -> str:
    """Compute canonical SHA-256 hex digest of raw UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize_text(text: str) -> str:
    """Lowercase text, strip punctuation, and collapse whitespace."""
    return " ".join(_TOKEN_RE.findall(text.lower()))


def ngram_shingles(text: str, k: int = 5) -> set[tuple[str, ...]]:
    """Extract normalized k-token shingles from text."""
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    tokens = _TOKEN_RE.findall(text.lower())
    if not tokens:
        return set()
    if len(tokens) < k:
        return {tuple(tokens)}
    return {tuple(tokens[i : i + k]) for i in range(len(tokens) - k + 1)}


def jaccard_similarity(a: set[tuple[str, ...]], b: set[tuple[str, ...]]) -> float:
    """Exact Jaccard similarity |A & B| / |A | B|."""
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a) + len(b) - inter
    return inter / union if union > 0 else 0.0


def _shingle_hashes_u64(shingles: set[tuple[str, ...]]) -> np.ndarray:
    """Deterministically hash shingles to uint64 values in [0, _MINHASH_PRIME)."""
    if not shingles:
        return np.empty(0, dtype=np.uint64)
    vals = [
        int.from_bytes(
            hashlib.blake2b("\x1f".join(s).encode("utf-8"), digest_size=4).digest(),
            "little",
        )
        % _MINHASH_PRIME
        for s in shingles
    ]
    return np.asarray(vals, dtype=np.uint64)


def _minhash_coeffs(num_perm: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    if num_perm < 1:
        raise ValueError(f"num_perm must be >= 1, got {num_perm}")
    rng = np.random.default_rng(seed)
    a = rng.integers(1, _MINHASH_PRIME, size=num_perm, dtype=np.uint64)
    b = rng.integers(0, _MINHASH_PRIME, size=num_perm, dtype=np.uint64)
    return a, b


def compute_minhash(
    shingles: set[tuple[str, ...]],
    *,
    num_perm: int = 128,
    seed: int = 42,
) -> np.ndarray:
    """Compute a deterministic MinHash signature of length ``num_perm``."""
    a, b = _minhash_coeffs(num_perm, seed)
    hashes = _shingle_hashes_u64(shingles)
    if hashes.size == 0:
        return np.full(num_perm, _MINHASH_PRIME, dtype=np.uint32)
    sig = ((a[:, None] * hashes[None, :] + b[:, None]) % _MINHASH_PRIME).min(axis=1)
    return sig.astype(np.uint32)


def minhash_similarity(sig_a: np.ndarray, sig_b: np.ndarray) -> float:
    """Estimate Jaccard similarity from two equal-length MinHash signatures."""
    if sig_a.shape != sig_b.shape:
        raise ValueError(f"Signature shapes differ: {sig_a.shape} vs {sig_b.shape}")
    if sig_a.size == 0:
        return 0.0
    return float(np.mean(sig_a == sig_b))


def _strip_docstring(body: list[ast.stmt]) -> list[ast.stmt]:
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        trimmed = body[1:]
        return trimmed if trimmed else [ast.Pass()]
    return body


class _ASTAlphaNormalizer(ast.NodeTransformer):
    """Canonicalize Python AST by stripping docstrings/annotations and alpha-renaming locals."""

    def __init__(self) -> None:
        self._imported: dict[str, str] = {}
        self._func_map: dict[str, str] = {}
        self._class_map: dict[str, str] = {}
        self._var_scopes: list[dict[str, str]] = [{}]
        self._var_counter = 0

    def _map_var(self, name: str) -> str:
        if name in _BUILTIN_NAMES:
            return name
        if name in self._imported:
            return self._imported[name]
        if name in self._func_map:
            return self._func_map[name]
        if name in self._class_map:
            return self._class_map[name]
        for scope in reversed(self._var_scopes):
            if name in scope:
                return scope[name]
        alias = f"v{self._var_counter}"
        self._var_counter += 1
        self._var_scopes[-1][name] = alias
        return alias

    def _map_func(self, name: str) -> str:
        if name.startswith("__") and name.endswith("__"):
            return name
        if name not in self._func_map:
            self._func_map[name] = f"fn{len(self._func_map)}"
        return self._func_map[name]

    def _map_class(self, name: str) -> str:
        if name not in self._class_map:
            self._class_map[name] = f"cls{len(self._class_map)}"
        return self._class_map[name]

    def visit_Module(self, node: ast.Module) -> ast.Module:
        node.body = _strip_docstring(node.body)
        # Pre-register top-level imports, functions, and classes so recursive/forward calls match.
        for stmt in node.body:
            if isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    local = alias.asname or alias.name.split(".")[0]
                    self._imported[local] = alias.name.split(".")[0]
            elif isinstance(stmt, ast.ImportFrom):
                for alias in stmt.names:
                    if alias.name != "*":
                        local = alias.asname or alias.name
                        self._imported[local] = alias.name
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self._map_func(stmt.name)
            elif isinstance(stmt, ast.ClassDef):
                self._map_class(stmt.name)
        self.generic_visit(node)
        return node

    def visit_Import(self, node: ast.Import) -> ast.Import:
        for alias in node.names:
            local = alias.asname or alias.name.split(".")[0]
            canonical = alias.name.split(".")[0]
            self._imported[local] = canonical
            if alias.asname is not None:
                alias.asname = None
        return node

    def visit_ImportFrom(self, node: ast.ImportFrom) -> ast.ImportFrom:
        for alias in node.names:
            if alias.name != "*":
                local = alias.asname or alias.name
                self._imported[local] = alias.name
                if alias.asname is not None:
                    alias.asname = None
        return node

    def _visit_func(
        self, node: ast.FunctionDef | ast.AsyncFunctionDef
    ) -> ast.FunctionDef | ast.AsyncFunctionDef:
        node.name = self._map_func(node.name)
        node.returns = None
        node.body = _strip_docstring(node.body)
        self._var_scopes.append({})
        for arg in (
            *node.args.posonlyargs,
            *node.args.args,
            *node.args.kwonlyargs,
        ):
            arg.annotation = None
            arg.arg = self._map_var(arg.arg)
        if node.args.vararg is not None:
            node.args.vararg.annotation = None
            node.args.vararg.arg = self._map_var(node.args.vararg.arg)
        if node.args.kwarg is not None:
            node.args.kwarg.annotation = None
            node.args.kwarg.arg = self._map_var(node.args.kwarg.arg)
        node.args.defaults = [self.visit(d) for d in node.args.defaults]
        node.args.kw_defaults = [
            self.visit(d) if d is not None else None for d in node.args.kw_defaults
        ]
        node.decorator_list = [self.visit(d) for d in node.decorator_list]
        node.body = [self.visit(s) for s in node.body]
        self._var_scopes.pop()
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.FunctionDef:
        return self._visit_func(node)  # type: ignore[return-value]

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AsyncFunctionDef:
        return self._visit_func(node)  # type: ignore[return-value]

    def visit_Lambda(self, node: ast.Lambda) -> ast.Lambda:
        self._var_scopes.append({})
        for arg in (
            *node.args.posonlyargs,
            *node.args.args,
            *node.args.kwonlyargs,
        ):
            arg.arg = self._map_var(arg.arg)
        if node.args.vararg is not None:
            node.args.vararg.arg = self._map_var(node.args.vararg.arg)
        if node.args.kwarg is not None:
            node.args.kwarg.arg = self._map_var(node.args.kwarg.arg)
        node.body = self.visit(node.body)
        self._var_scopes.pop()
        return node

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.ClassDef:
        node.name = self._map_class(node.name)
        node.body = _strip_docstring(node.body)
        self.generic_visit(node)
        return node

    def visit_AnnAssign(self, node: ast.AnnAssign) -> ast.AST:
        target = self.visit(node.target)
        if node.value is not None:
            value = self.visit(node.value)
            return ast.copy_location(ast.Assign(targets=[target], value=value), node)
        return ast.copy_location(ast.Pass(), node)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> ast.ExceptHandler:
        if node.name is not None:
            node.name = self._map_var(node.name)
        self.generic_visit(node)
        return node

    def visit_Name(self, node: ast.Name) -> ast.Name:
        node.id = self._map_var(node.id)
        return node


def _parse_and_normalize_ast(source: str, min_ast_nodes: int = 8) -> ast.Module | None:
    stripped = source.strip()
    if not stripped:
        return None
    try:
        tree = ast.parse(stripped)
    except SyntaxError:
        return None

    # Require substantive Python code rather than prose that accidentally parses as a Name/Expr.
    node_count = sum(1 for _ in ast.walk(tree))
    if node_count < min_ast_nodes:
        return None
    has_code_construct = any(
        isinstance(
            n,
            (
                ast.FunctionDef,
                ast.AsyncFunctionDef,
                ast.ClassDef,
                ast.For,
                ast.While,
                ast.If,
                ast.Assign,
                ast.AugAssign,
                ast.AnnAssign,
                ast.Return,
                ast.Import,
                ast.ImportFrom,
                ast.ListComp,
                ast.DictComp,
                ast.SetComp,
                ast.Lambda,
            ),
        )
        for n in ast.walk(tree)
    )
    if not has_code_construct:
        return None

    normalized = _ASTAlphaNormalizer().visit(tree)
    ast.fix_missing_locations(normalized)
    return normalized


def normalize_python_ast(source: str, *, min_ast_nodes: int = 8) -> str | None:
    """Return structurally normalized Python code with comments/docstrings/var-names canonicalized.

    Returns ``None`` if ``source`` is not valid substantive Python code.
    """
    tree = _parse_and_normalize_ast(source, min_ast_nodes=min_ast_nodes)
    if tree is None:
        return None
    return ast.unparse(tree)


def ast_structural_hash(source: str, *, min_ast_nodes: int = 8) -> str | None:
    """Compute SHA-256 of the structurally normalized Python AST dump."""
    tree = _parse_and_normalize_ast(source, min_ast_nodes=min_ast_nodes)
    if tree is None:
        return None
    dump = ast.dump(tree, annotate_fields=True, include_attributes=False)
    return hashlib.sha256(dump.encode("utf-8")).hexdigest()


def _select_lsh_bands(num_perm: int, threshold: float) -> tuple[int, int]:
    """Choose (bands, rows_per_band) with bands * rows <= num_perm tuned to threshold."""
    best = (num_perm, 1)
    best_score = -1.0
    for rows in range(1, num_perm + 1):
        bands = num_perm // rows
        if bands < 1:
            continue
        p_hit = 1.0 - (1.0 - threshold**rows) ** bands
        p_low = 1.0 - (1.0 - (0.2 * threshold) ** rows) ** bands
        score = p_hit - 0.5 * p_low
        if p_hit >= 0.90 and score > best_score:
            best_score = score
            best = (bands, rows)
    return best


class MinHashIndex:
    """MinHash + LSH band index for sub-linear near-duplicate lookup."""

    def __init__(
        self,
        *,
        num_perm: int = 128,
        ngram_k: int = 5,
        threshold: float = 0.5,
        seed: int = 42,
    ) -> None:
        if not (0.0 < threshold <= 1.0):
            raise ValueError(f"threshold must be in (0, 1], got {threshold}")
        self.num_perm = num_perm
        self.ngram_k = ngram_k
        self.threshold = threshold
        self.seed = seed
        self._a, self._b = _minhash_coeffs(num_perm, seed)
        self.bands, self.rows = _select_lsh_bands(num_perm, threshold)
        self._buckets: list[dict[bytes, list[int]]] = [defaultdict(list) for _ in range(self.bands)]
        self._signatures: list[np.ndarray] = []
        self._shingles: list[set[tuple[str, ...]]] = []

    def signature_for_shingles(self, shingles: set[tuple[str, ...]]) -> np.ndarray:
        hashes = _shingle_hashes_u64(shingles)
        if hashes.size == 0:
            return np.full(self.num_perm, _MINHASH_PRIME, dtype=np.uint32)
        sig = ((self._a[:, None] * hashes[None, :] + self._b[:, None]) % _MINHASH_PRIME).min(axis=1)
        return sig.astype(np.uint32)

    def add(self, text: str) -> int:
        """Insert a document into the index and return its 0-based index."""
        shingles = ngram_shingles(text, k=self.ngram_k)
        sig = self.signature_for_shingles(shingles)
        doc_idx = len(self._signatures)
        self._signatures.append(sig)
        self._shingles.append(shingles)
        if shingles:
            for band_idx in range(self.bands):
                start = band_idx * self.rows
                key = sig[start : start + self.rows].tobytes()
                self._buckets[band_idx][key].append(doc_idx)
        return doc_idx

    def query(self, text: str, *, verify_exact_jaccard: bool = True) -> list[tuple[int, float]]:
        """Query index for documents meeting ``self.threshold`` similarity."""
        shingles = ngram_shingles(text, k=self.ngram_k)
        if not shingles or not self._signatures:
            return []
        sig = self.signature_for_shingles(shingles)

        candidates: set[int] = set()
        for band_idx in range(self.bands):
            start = band_idx * self.rows
            key = sig[start : start + self.rows].tobytes()
            bucket = self._buckets[band_idx].get(key)
            if bucket:
                candidates.update(bucket)

        results: list[tuple[int, float]] = []
        for cand_idx in sorted(candidates):
            mh_sim = float(np.mean(sig == self._signatures[cand_idx]))
            if verify_exact_jaccard:
                if mh_sim >= max(0.0, self.threshold - 0.15):
                    exact = jaccard_similarity(shingles, self._shingles[cand_idx])
                    if exact >= self.threshold:
                        results.append((cand_idx, exact))
            elif mh_sim >= self.threshold:
                results.append((cand_idx, mh_sim))

        results.sort(key=lambda pair: pair[1], reverse=True)
        return results


class ContaminationAuditor:
    """Multi-layer contamination auditor comparing training and evaluation corpora."""

    def __init__(
        self,
        *,
        ngram_k: int = 5,
        num_perm: int = 128,
        jaccard_threshold: float = 0.5,
        ast_jaccard_threshold: float = 0.75,
        enable_ast: bool = True,
        min_ast_nodes: int = 8,
        seed: int = 42,
    ) -> None:
        self.ngram_k = ngram_k
        self.num_perm = num_perm
        self.jaccard_threshold = jaccard_threshold
        self.ast_jaccard_threshold = ast_jaccard_threshold
        self.enable_ast = enable_ast
        self.min_ast_nodes = min_ast_nodes
        self.seed = seed

    def audit(
        self,
        train_docs: Sequence[str],
        eval_docs: Sequence[str],
        *,
        train_ids: Sequence[str] | None = None,
        eval_ids: Sequence[str] | None = None,
    ) -> ContaminationReport:
        """Scan eval_docs for exact, n-gram/MinHash, and Python AST overlap in train_docs."""
        if train_ids is not None and len(train_ids) != len(train_docs):
            raise ValueError("train_ids length must match train_docs.")
        if eval_ids is not None and len(eval_ids) != len(eval_docs):
            raise ValueError("eval_ids length must match eval_docs.")

        t0 = time.perf_counter()

        exact_map: dict[str, int] = {}
        ast_hash_map: dict[str, int] = {}
        text_index = MinHashIndex(
            num_perm=self.num_perm,
            ngram_k=self.ngram_k,
            threshold=self.jaccard_threshold,
            seed=self.seed,
        )
        ast_index = MinHashIndex(
            num_perm=self.num_perm,
            ngram_k=self.ngram_k,
            threshold=self.ast_jaccard_threshold,
            seed=self.seed + 1,
        )
        ast_index_to_train: list[int] = []

        for idx, doc in enumerate(train_docs):
            h = exact_hash(doc)
            exact_map.setdefault(h, idx)
            text_index.add(doc)
            if self.enable_ast:
                tree = _parse_and_normalize_ast(doc, min_ast_nodes=self.min_ast_nodes)
                if tree is not None:
                    dump = ast.dump(tree, annotate_fields=True, include_attributes=False)
                    ah = hashlib.sha256(dump.encode("utf-8")).hexdigest()
                    ast_hash_map.setdefault(ah, idx)
                    ast_index.add(ast.unparse(tree))
                    ast_index_to_train.append(idx)

        matches: list[ContaminationMatch] = []
        flagged_eval: set[int] = set()

        for e_idx, doc in enumerate(eval_docs):
            e_id = eval_ids[e_idx] if eval_ids is not None else None
            h = exact_hash(doc)
            if h in exact_map:
                t_idx = exact_map[h]
                matches.append(
                    ContaminationMatch(
                        eval_index=e_idx,
                        train_index=t_idx,
                        eval_id=e_id,
                        train_id=train_ids[t_idx] if train_ids is not None else None,
                        match_type="exact_hash",
                        similarity=1.0,
                    )
                )
                flagged_eval.add(e_idx)
                continue

            matched = False
            if self.enable_ast:
                tree = _parse_and_normalize_ast(doc, min_ast_nodes=self.min_ast_nodes)
                if tree is not None:
                    dump = ast.dump(tree, annotate_fields=True, include_attributes=False)
                    ah = hashlib.sha256(dump.encode("utf-8")).hexdigest()
                    if ah in ast_hash_map:
                        t_idx = ast_hash_map[ah]
                        matches.append(
                            ContaminationMatch(
                                eval_index=e_idx,
                                train_index=t_idx,
                                eval_id=e_id,
                                train_id=train_ids[t_idx] if train_ids is not None else None,
                                match_type="ast_exact",
                                similarity=1.0,
                            )
                        )
                        flagged_eval.add(e_idx)
                        matched = True
                    else:
                        ast_hits = ast_index.query(ast.unparse(tree), verify_exact_jaccard=True)
                        if ast_hits:
                            ast_pos, sim = ast_hits[0]
                            t_idx = ast_index_to_train[ast_pos]
                            matches.append(
                                ContaminationMatch(
                                    eval_index=e_idx,
                                    train_index=t_idx,
                                    eval_id=e_id,
                                    train_id=train_ids[t_idx] if train_ids is not None else None,
                                    match_type="ast_near_dup",
                                    similarity=sim,
                                )
                            )
                            flagged_eval.add(e_idx)
                            matched = True

            if not matched:
                text_hits = text_index.query(doc, verify_exact_jaccard=True)
                if text_hits:
                    t_idx, sim = text_hits[0]
                    matches.append(
                        ContaminationMatch(
                            eval_index=e_idx,
                            train_index=t_idx,
                            eval_id=e_id,
                            train_id=train_ids[t_idx] if train_ids is not None else None,
                            match_type="ngram_jaccard",
                            similarity=sim,
                        )
                    )
                    flagged_eval.add(e_idx)

        elapsed = max(time.perf_counter() - t0, 1e-9)
        total_docs = len(train_docs) + len(eval_docs)
        rate = (len(flagged_eval) / len(eval_docs)) if eval_docs else 0.0

        return ContaminationReport(
            total_train=len(train_docs),
            total_eval=len(eval_docs),
            flagged_eval_count=len(flagged_eval),
            contamination_rate=rate,
            matches=matches,
            elapsed_seconds=elapsed,
            docs_per_second=total_docs / elapsed,
        )
