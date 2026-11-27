# EVOLVE-BLOCK-START
import heapq


def pack_prefix_trees(sequences, max_tokens_per_tree, num_ranks):
    """Faithful port of verl karmarkar_karp sequence balancing (8612d02) + per-rank FFD bin packing."""
    seqlen_list = [len(s) for s in sequences]

    class _Set:
        def __init__(self):
            self.sum = 0
            self.items = []

        def add(self, idx, val):
            self.items.append((idx, val))
            self.sum += val

        def merge(self, other):
            for idx, val in other.items:
                self.items.append((idx, val))
                self.sum += val

        def __lt__(self, other):
            if self.sum != other.sum:
                return self.sum < other.sum
            if len(self.items) != len(other.items):
                return len(self.items) < len(other.items)
            return self.items < other.items

    class _State:
        def __init__(self, items, k):
            self.k = k
            self.sets = [_Set() for _ in range(k)]
            for i, (idx, seqlen) in enumerate(items):
                self.sets[i].add(idx, seqlen)
            self.sets.sort(reverse=True)

        def merge(self, other):
            for i in range(self.k):
                self.sets[i].merge(other.sets[self.k - 1 - i])
            self.sets.sort(reverse=True)

        @property
        def spread(self):
            return self.sets[0].sum - self.sets[-1].sum

        def __lt__(self, other):
            if self.spread != other.spread:
                return self.spread > other.spread
            return self.sets[0] > other.sets[0]

    sorted_seqlen = sorted([(slen, i) for i, slen in enumerate(seqlen_list)])
    pq = []
    for slen, i in sorted_seqlen:
        heapq.heappush(pq, _State([(i, slen)], num_ranks))
    while len(pq) > 1:
        s0 = heapq.heappop(pq)
        s1 = heapq.heappop(pq)
        s0.merge(s1)
        heapq.heappush(pq, s0)

    partitions = [[idx for idx, _ in st.items] for st in pq[0].sets]

    # Within each rank, chunk into max_tokens_per_tree micro-batches via FFD (prefix-blind, as in verl)
    result = []
    for rank_id, part in enumerate(partitions):
        bins = []
        bin_loads = []
        for sid in sorted(part, key=lambda i: len(sequences[i]), reverse=True):
            slen = len(sequences[sid])
            placed = False
            for b_idx in range(len(bins)):
                if bin_loads[b_idx] + slen <= max_tokens_per_tree:
                    bins[b_idx].append(sid)
                    bin_loads[b_idx] += slen
                    placed = True
                    break
            if not placed:
                bins.append([sid])
                bin_loads.append(slen)
        for b in bins:
            result.append((rank_id, b))
    return result
# EVOLVE-BLOCK-END
