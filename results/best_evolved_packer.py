# EVOLVE-BLOCK-START
import heapq


def pack_prefix_trees(sequences, max_tokens_per_tree, num_ranks):
    """Prefix-trie cost-optimal packing with makespan-driven rank balancing."""
    n = len(sequences)
    if n == 0:
        return [(0, [])]

    M = max_tokens_per_tree
    R = num_ranks
    inv_M_06 = 0.6 / M
    fixed_cost = 0.08 * M

    # 1. Lexicographical sort of sequence indices & fast adjacent LCP
    order = sorted(range(n), key=sequences.__getitem__)
    seqs_sorted = [sequences[i] for i in order]
    lengths = [len(s) for s in seqs_sorted]

    lcp = [0] * n
    for i in range(1, n):
        a = seqs_sorted[i - 1]
        b = seqs_sorted[i]
        la = lengths[i - 1]
        lb = lengths[i]
        lim = la if la < lb else lb
        if lim == 0 or a[0] != b[0]:
            continue
        k = 1
        while k + 32 <= lim and a[k:k + 32] == b[k:k + 32]:
            k += 32
        while k < lim and a[k] == b[k]:
            k += 1
        lcp[i] = k

    # 2. Bottom-up LCP-interval merging with exact delta-cost criterion
    def merge_at_depth(trees, d):
        if len(trees) <= 1:
            return trees
        thresh = d + inv_M_06 * d * d + fixed_cost
        if len(trees) == 2:
            t1, t2 = trees[0], trees[1]
            u1, u2 = t1[0], t2[0]
            new_u = u1 + u2 - d
            if new_u <= M and 1.2 * (u1 - d) * (u2 - d) / M <= thresh + 1e-12:
                t1[1].extend(t2[1])
                return [[new_u, t1[1]]]
            return trees
        heapq.heapify(trees)
        while len(trees) >= 2:
            t1 = heapq.heappop(trees)
            u1 = t1[0]
            t2 = trees[0]
            u2 = t2[0]
            new_u = u1 + u2 - d
            if new_u <= M and 1.2 * (u1 - d) * (u2 - d) / M <= thresh + 1e-12:
                heapq.heappop(trees)
                t1[1].extend(t2[1])
                heapq.heappush(trees, [new_u, t1[1]])
            else:
                trees.append(t1)
                break
        return trees

    stack = []
    pending = [[lengths[0], [0]]]
    for i in range(1, n):
        cur_lcp = lcp[i]
        while stack and stack[-1][0] > cur_lcp:
            d, group = stack.pop()
            group.extend(pending)
            pending = merge_at_depth(group, d)
        if stack and stack[-1][0] == cur_lcp:
            stack[-1][1].extend(pending)
        else:
            stack.append([cur_lcp, pending])
        pending = [[lengths[i], [i]]]

    while stack:
        d, group = stack.pop()
        group.extend(pending)
        pending = merge_at_depth(group, d)

    trees = pending

    if R <= 1:
        return [(0, [order[p] for p in t[1]]) for t in trees]

    # 3. LPT scheduling + local move/swap load balancing across ranks
    costs = [u + inv_M_06 * u * u + fixed_cost for u, _ in trees]
    sorted_t = sorted(range(len(trees)), key=costs.__getitem__, reverse=True)

    rank_trees = [[] for _ in range(R)]
    rank_loads = [0.0] * R
    heap = [(0.0, r) for r in range(R)]
    heapq.heapify(heap)
    for t_idx in sorted_t:
        ld, r = heapq.heappop(heap)
        rank_trees[r].append(t_idx)
        ld += costs[t_idx]
        rank_loads[r] = ld
        heapq.heappush(heap, (ld, r))

    def local_balance():
        for _ in range(100):
            max_r = max(range(R), key=rank_loads.__getitem__)
            max_ld = rank_loads[max_r]
            best_val = max_ld
            best_act = None
            rt_max = rank_trees[max_r]
            for i, t1 in enumerate(rt_max):
                c1 = costs[t1]
                for r in range(R):
                    if r == max_r:
                        continue
                    lr = rank_loads[r]
                    np = max_ld - c1
                    nr = lr + c1
                    cand = np if np > nr else nr
                    if cand < best_val - 1e-9:
                        best_val = cand
                        best_act = (0, i, r, 0)
                    for j, t2 in enumerate(rank_trees[r]):
                        c2 = costs[t2]
                        if c1 > c2 + 1e-9:
                            diff = c1 - c2
                            np2 = max_ld - diff
                            nr2 = lr + diff
                            cand2 = np2 if np2 > nr2 else nr2
                            if cand2 < best_val - 1e-9:
                                best_val = cand2
                                best_act = (1, i, r, j)
            if best_act is None:
                break
            kind, i, r, j = best_act
            if kind == 0:
                t1 = rt_max.pop(i)
                rank_trees[r].append(t1)
                c1 = costs[t1]
                rank_loads[max_r] -= c1
                rank_loads[r] += c1
            else:
                t1 = rt_max[i]
                t2 = rank_trees[r][j]
                rt_max[i] = t2
                rank_trees[r][j] = t1
                diff = costs[t1] - costs[t2]
                rank_loads[max_r] -= diff
                rank_loads[r] += diff

    local_balance()

    # 4. Makespan-driven tree splitting to eliminate residual straggler imbalance
    max_splits = 2 * R if R < 16 else 32
    for _ in range(max_splits):
        max_r = max(range(R), key=rank_loads.__getitem__)
        min_r = min(range(R), key=rank_loads.__getitem__)
        max_ld = rank_loads[max_r]
        min_ld = rank_loads[min_r]
        if max_ld <= min_ld * 1.002 + 1e-9:
            break

        best_score = max_ld - 1e-9
        best_split = None

        for list_idx, t_idx in enumerate(rank_trees[max_r]):
            pos = trees[t_idx][1]
            k = len(pos)
            if k < 2:
                continue
            pos = sorted(pos)
            inner_lcp = [0] * k
            for j in range(1, k):
                a_idx = pos[j - 1]
                b_idx = pos[j]
                if b_idx == a_idx + 1:
                    inner_lcp[j] = lcp[b_idx]
                else:
                    inner_lcp[j] = min(lcp[a_idx + 1:b_idx + 1])

            pref_u = [0] * (k + 1)
            pref_u[1] = lengths[pos[0]]
            for j in range(1, k):
                pref_u[j + 1] = pref_u[j] + lengths[pos[j]] - inner_lcp[j]

            total_u = pref_u[k]
            c_old = costs[t_idx]
            base_max = max_ld - c_old

            for s in range(1, k):
                u1 = pref_u[s]
                u2 = total_u - u1 + inner_lcp[s]
                c1 = u1 + inv_M_06 * u1 * u1 + fixed_cost
                c2 = u2 + inv_M_06 * u2 * u2 + fixed_cost

                m1 = base_max + c1
                m2 = min_ld + c2
                pair_max = m1 if m1 > m2 else m2
                if pair_max < best_score:
                    best_score = pair_max
                    best_split = (list_idx, t_idx, pos, s, u1, u2, c1, c2, True)

                m1 = base_max + c2
                m2 = min_ld + c1
                pair_max = m1 if m1 > m2 else m2
                if pair_max < best_score:
                    best_score = pair_max
                    best_split = (list_idx, t_idx, pos, s, u1, u2, c1, c2, False)

        if best_split is None:
            break

        list_idx, t_idx, pos, s, u1, u2, c1, c2, keep_left = best_split
        c_old = costs[t_idx]
        left_pos = pos[:s]
        right_pos = pos[s:]
        new_idx = len(trees)

        if keep_left:
            trees[t_idx] = [u1, left_pos]
            costs[t_idx] = c1
            trees.append([u2, right_pos])
            costs.append(c2)
            rank_trees[min_r].append(new_idx)
            rank_loads[max_r] += c1 - c_old
            rank_loads[min_r] += c2
        else:
            trees[t_idx] = [u2, right_pos]
            costs[t_idx] = c2
            trees.append([u1, left_pos])
            costs.append(c1)
            rank_trees[min_r].append(new_idx)
            rank_loads[max_r] += c2 - c_old
            rank_loads[min_r] += c1

        local_balance()

    result = []
    for r in range(R):
        for t_idx in rank_trees[r]:
            pos_list = trees[t_idx][1]
            if pos_list:
                result.append((r, [order[p] for p in pos_list]))
    return result
# EVOLVE-BLOCK-END