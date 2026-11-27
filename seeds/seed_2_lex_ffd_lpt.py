# EVOLVE-BLOCK-START
import heapq


def pack_prefix_trees(sequences, max_tokens_per_tree, num_ranks):
    """Strong human baseline: lexicographical prefix order + streaming LCP tree fill + LPT rank schedule."""
    n = len(sequences)
    if n == 0:
        return []

    def lcp_len(a, b):
        lim = min(len(a), len(b))
        k = 0
        while k + 32 <= lim and a[k : k + 32] == b[k : k + 32]:
            k += 32
        while k < lim and a[k] == b[k]:
            k += 1
        return k

    order = sorted(range(n), key=lambda i: sequences[i])
    trees = []
    cur_group = [order[0]]
    cur_tokens = len(sequences[order[0]])
    for pos in range(1, n):
        sid = order[pos]
        prev_sid = order[pos - 1]
        add = len(sequences[sid]) - lcp_len(sequences[prev_sid], sequences[sid])
        if cur_tokens + add <= max_tokens_per_tree:
            cur_group.append(sid)
            cur_tokens += add
        else:
            trees.append((cur_tokens, cur_group))
            cur_group = [sid]
            cur_tokens = len(sequences[sid])
    trees.append((cur_tokens, cur_group))

    def cost(u):
        return u + 0.6 * (u * u / max_tokens_per_tree) + 0.08 * max_tokens_per_tree

    # LPT rank scheduling
    rank_heap = [(0.0, r) for r in range(num_ranks)]
    heapq.heapify(rank_heap)
    result = []
    for u, grp in sorted(trees, key=lambda x: x[0], reverse=True):
        load, r = heapq.heappop(rank_heap)
        result.append((r, grp))
        heapq.heappush(rank_heap, (load + cost(u), r))
    return result
# EVOLVE-BLOCK-END
