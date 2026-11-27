# EVOLVE-BLOCK-START
import heapq


def pack_prefix_trees(sequences, max_tokens_per_tree, num_ranks):
    """Prefix-signature subtree grouping + Best-Fit tree merging + LPT rank assignment."""
    n = len(sequences)
    if n == 0:
        return []

    def exact_tokens(seq_ids):
        if len(seq_ids) == 1:
            return len(sequences[seq_ids[0]])
        ordered = sorted(sequences[i] for i in seq_ids)
        total = len(ordered[0])
        for k in range(1, len(ordered)):
            a, b = ordered[k - 1], ordered[k]
            lim = min(len(a), len(b))
            c = 0
            while c + 32 <= lim and a[c : c + 32] == b[c : c + 32]:
                c += 32
            while c < lim and a[c] == b[c]:
                c += 1
            total += len(b) - c
        return total

    # Group by coarse prefix signature (first 64 tokens) first
    buckets = {}
    for i, s in enumerate(sequences):
        sig = tuple(s[:64])
        buckets.setdefault(sig, []).append(i)

    # Split oversized buckets along lex order, then best-fit merge smaller buckets
    trees = []
    for grp in buckets.values():
        grp_sorted = sorted(grp, key=lambda i: sequences[i])
        cur = []
        for sid in grp_sorted:
            cand = cur + [sid]
            if exact_tokens(cand) <= max_tokens_per_tree:
                cur = cand
            else:
                if cur:
                    trees.append([exact_tokens(cur), cur])
                cur = [sid]
        if cur:
            trees.append([exact_tokens(cur), cur])

    # Best-fit merge pass across remaining trees
    trees.sort(key=lambda x: x[0], reverse=True)
    merged = []
    for u, grp in trees:
        best_idx = -1
        best_u = max_tokens_per_tree + 1
        for m_idx, (mu, mgrp) in enumerate(merged):
            if mu + u <= max_tokens_per_tree:
                cand_u = exact_tokens(mgrp + grp)
                if cand_u <= max_tokens_per_tree and cand_u < best_u:
                    best_u = cand_u
                    best_idx = m_idx
        if best_idx >= 0:
            merged[best_idx][0] = best_u
            merged[best_idx][1].extend(grp)
        else:
            merged.append([u, list(grp)])

    def cost(u):
        return u + 0.6 * (u * u / max_tokens_per_tree) + 0.08 * max_tokens_per_tree

    rank_heap = [(0.0, r) for r in range(num_ranks)]
    heapq.heapify(rank_heap)
    out = []
    for u, grp in sorted(merged, key=lambda x: x[0], reverse=True):
        load, r = heapq.heappop(rank_heap)
        out.append((r, grp))
        heapq.heappush(rank_heap, (load + cost(u), r))
    return out
# EVOLVE-BLOCK-END
