from __future__ import annotations


def _edit_distance(ref: list[str], hyp: list[str]) -> int:
    m, n = len(ref), len(hyp)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )
    return dp[m][n]


def word_error_rate(ref_texts: list[str], hyp_texts: list[str]) -> float:
    total_words = 0
    total_errors = 0
    for ref, hyp in zip(ref_texts, hyp_texts):
        ref_words = ref.strip().split()
        hyp_words = hyp.strip().split()
        total_words += max(1, len(ref_words))
        total_errors += _edit_distance(ref_words, hyp_words)
    return total_errors / total_words

