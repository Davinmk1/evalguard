"""Verification tests for evalguard.contamination."""

from __future__ import annotations

import pytest

from evalguard.contamination import (
    ContaminationAuditor,
    MinHashIndex,
    ast_structural_hash,
    compute_minhash,
    exact_hash,
    jaccard_similarity,
    minhash_similarity,
    ngram_shingles,
    normalize_python_ast,
    normalize_text,
)

TRAIN_FUNCTIONS = [
    '''
def binary_search(arr, target):
    """Locate target in a sorted list."""
    lo, hi = 0, len(arr) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if arr[mid] == target:
            return mid
        if arr[mid] < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1
''',
    '''
def merge_sort(items):
    if len(items) <= 1:
        return list(items)
    mid = len(items) // 2
    left = merge_sort(items[:mid])
    right = merge_sort(items[mid:])
    out = []
    i = j = 0
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            out.append(left[i])
            i += 1
        else:
            out.append(right[j])
            j += 1
    out.extend(left[i:])
    out.extend(right[j:])
    return out
''',
    '''
def sieve_primes(limit):
    if limit < 2:
        return []
    flags = [True] * (limit + 1)
    flags[0] = flags[1] = False
    p = 2
    while p * p <= limit:
        if flags[p]:
            for mult in range(p * p, limit + 1, p):
                flags[mult] = False
        p += 1
    return [n for n, is_prime in enumerate(flags) if is_prime]
''',
    '''
def levenshtein(src, dst):
    m, n = len(src), len(dst)
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        curr = [i] + [0] * n
        for j in range(1, n + 1):
            cost = 0 if src[i - 1] == dst[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[n]
''',
]

DISTINCT_CLEAN_FUNCTIONS = [
    '''
def gcd_euclid(a, b):
    while b != 0:
        a, b = b, a % b
    return abs(a)
''',
    '''
def matrix_multiply(mat_a, mat_b):
    rows_a = len(mat_a)
    cols_a = len(mat_a[0])
    cols_b = len(mat_b[0])
    result = [[0.0] * cols_b for _ in range(rows_a)]
    for r in range(rows_a):
        for k in range(cols_a):
            val = mat_a[r][k]
            for c in range(cols_b):
                result[r][c] += val * mat_b[k][c]
    return result
''',
    '''
def knapsack_zero_one(weights, values, capacity):
    dp = [0] * (capacity + 1)
    for w, v in zip(weights, values):
        for cap in range(capacity, w - 1, -1):
            cand = dp[cap - w] + v
            if cand > dp[cap]:
                dp[cap] = cand
    return dp[capacity]
''',
    '''
def topological_kahn(num_nodes, edges):
    indeg = [0] * num_nodes
    adj = [[] for _ in range(num_nodes)]
    for u, v in edges:
        adj[u].append(v)
        indeg[v] += 1
    queue = [i for i in range(num_nodes) if indeg[i] == 0]
    order = []
    head = 0
    while head < len(queue):
        u = queue[head]
        head += 1
        order.append(u)
        for nxt in adj[u]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                queue.append(nxt)
    return order if len(order) == num_nodes else []
''',
]


def test_exact_whitespace_and_ast_renamed_leaks_zero_fp() -> None:
    """100% recall across exact, whitespace/comment, and AST-renamed leaks with 0% FP."""
    exact_leak = TRAIN_FUNCTIONS[0]

    whitespace_comment_leak = '''
# Modified spacing and comment injected
def merge_sort(  items ):
    """Different docstring added here."""
    if len( items ) <= 1:
        return list( items )
    mid = len( items ) // 2
    left = merge_sort( items[:mid] )
    right = merge_sort( items[mid:] )
    out = []
    i = j = 0
    # merge loop
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            out.append(left[i])
            i += 1
        else:
            out.append(right[j])
            j += 1
    out.extend(left[i:])
    out.extend(right[j:])
    return out
'''

    ast_renamed_leak_1 = '''
def find_target_position(sorted_nums: list[int], query: int) -> int:
    # Renamed function, parameters, local variables, and added type annotations.
    start_idx, end_idx = 0, len(sorted_nums) - 1
    while start_idx <= end_idx:
        pivot = (start_idx + end_idx) // 2
        if sorted_nums[pivot] == query:
            return pivot
        if sorted_nums[pivot] < query:
            start_idx = pivot + 1
        else:
            end_idx = pivot - 1
    return -1
'''

    ast_renamed_leak_2 = '''
def compute_edit_distance(word_one, word_two):
    rows, cols = len(word_one), len(word_two)
    above = list(range(cols + 1))
    for r_idx in range(1, rows + 1):
        row_buf = [r_idx] + [0] * cols
        for c_idx in range(1, cols + 1):
            sub_cost = 0 if word_one[r_idx - 1] == word_two[c_idx - 1] else 1
            row_buf[c_idx] = min(
                above[c_idx] + 1, row_buf[c_idx - 1] + 1, above[c_idx - 1] + sub_cost
            )
        above = row_buf
    return above[cols]
'''

    eval_docs = [
        exact_leak,
        whitespace_comment_leak,
        ast_renamed_leak_1,
        ast_renamed_leak_2,
        *DISTINCT_CLEAN_FUNCTIONS,
    ]
    eval_ids = [
        "leak_exact",
        "leak_ws",
        "leak_ast_1",
        "leak_ast_2",
        "clean_gcd",
        "clean_matmul",
        "clean_knapsack",
        "clean_topo",
    ]

    auditor = ContaminationAuditor(ngram_k=5, num_perm=128, jaccard_threshold=0.5)
    report = auditor.audit(TRAIN_FUNCTIONS, eval_docs, eval_ids=eval_ids)

    flagged_ids = {m.eval_id for m in report.matches}
    assert flagged_ids == {"leak_exact", "leak_ws", "leak_ast_1", "leak_ast_2"}
    assert report.flagged_eval_count == 4

    by_id = {m.eval_id: m for m in report.matches}
    assert by_id["leak_exact"].match_type == "exact_hash"
    assert by_id["leak_ast_1"].match_type == "ast_exact"
    assert by_id["leak_ast_2"].match_type == "ast_exact"


def test_minhash_and_prose_near_duplicate_detection() -> None:
    """MinHash approximates exact Jaccard closely and catches punctuation/whitespace edits."""
    train_prose = [
        (
            "In statistical learning theory, uniform convergence over a hypothesis class "
            "bounds the generalization gap between empirical risk and population risk."
        ),
        (
            "Transformer self-attention computes scaled dot products between query and key "
            "vectors before applying softmax normalization to weight value projections."
        ),
    ]
    eval_perturbed = (
        "In statistical learning theory: uniform convergence over a hypothesis class, "
        "bounds the generalization gap between empirical risk and population risk!"
    )
    eval_clean = (
        "Convolutional neural networks share spatial kernel weights across image patches "
        "to induce translation equivariance in visual feature maps."
    )

    s1 = ngram_shingles(train_prose[0], k=5)
    s2 = ngram_shingles(eval_perturbed, k=5)
    assert jaccard_similarity(s1, s2) == 1.0
    assert normalize_text(train_prose[0]) == normalize_text(eval_perturbed)
    assert exact_hash(train_prose[0]) != exact_hash(eval_perturbed)

    sig1 = compute_minhash(s1, num_perm=128)
    sig2 = compute_minhash(s2, num_perm=128)
    assert minhash_similarity(sig1, sig2) == 1.0

    idx = MinHashIndex(num_perm=128, ngram_k=5, threshold=0.5)
    for doc in train_prose:
        idx.add(doc)
    hits = idx.query(eval_perturbed)
    assert len(hits) == 1 and hits[0][0] == 0 and hits[0][1] == 1.0
    assert idx.query(eval_clean) == []


def test_ast_normalization_handles_non_python_and_aliases() -> None:
    assert normalize_python_ast("This is plain English prose, not valid Python!") is None
    assert ast_structural_hash("x = 1") is None  # Below min_ast_nodes threshold.

    src_a = """
import math as m
def hyp(dx, dy):
    return m.sqrt(dx * dx + dy * dy)
"""
    src_b = """
import math
def norm2(u, v):
    '''Euclidean norm.'''
    return math.sqrt(u * u + v * v)
"""
    assert ast_structural_hash(src_a) == ast_structural_hash(src_b)
    assert normalize_python_ast(src_a) == normalize_python_ast(src_b)

    with pytest.raises(ValueError):
        ngram_shingles("hello world", k=0)
