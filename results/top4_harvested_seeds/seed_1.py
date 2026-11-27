# EVOLVE-BLOCK-START
import bisect
import heapq
import math


def pack_prefix_trees(sequences, max_tokens_per_tree, num_ranks):
    """Compressed prefix-trie optimal packing + cost-aware polish + makespan rank scheduling."""
    n = len(sequences)
    if n == 0:
        return []
    m_cap = max_tokens_per_tree
    if num_ranks < 1:
        num_ranks = 1

    # 1. Global lexicographical sort + exponential-galloping LCP
    order = sorted(range(n), key=sequences.__getitem__)
    lengths = [len(sequences[i]) for i in order]
    lcp = [0] * n
    for i in range(1, n):
        a = sequences[order[i - 1]]
        b = sequences[order[i]]
        lim = len(a)
        lb = len(b)
        if lb < lim:
            lim = lb
        if lim == 0 or a[0] != b[0]:
            continue
        lo = 1
        step = 8
        while lo + step <= lim and a[lo : lo + step] == b[lo : lo + step]:
            lo += step
            step <<= 1
        hi = lo + step
        if hi > lim:
            hi = lim
        while lo < hi:
            mid = (lo + hi + 1) >> 1
            if a[lo:mid] == b[lo:mid]:
                lo = mid
            else:
                hi = mid - 1
        lcp[i] = lo

    launch = 0.08 * m_cap

    def cost(u):
        return u + 0.6 * (u * u) / m_cap + launch

    deep_thresh = 13 * m_cap

    def pack_at_node(d, trees):
        if len(trees) <= 1:
            return trees

        zeros = []
        pos_trees = []
        for t in trees:
            if t[0] == d:
                zeros.append(t)
            else:
                pos_trees.append(t)

        if not pos_trees:
            merged_ids = []
            for t in zeros:
                merged_ids.extend(t[1])
            return [[d, merged_ids]]

        if zeros:
            z_ids = []
            for t in zeros:
                z_ids.extend(t[1])
            base = list(pos_trees[0][1])
            base.extend(z_ids)
            pos_trees[0] = [pos_trees[0][0], base]

        if len(pos_trees) == 1:
            return pos_trees

        cap = m_cap - d
        if cap <= 0:
            return pos_trees

        pos_trees.sort(key=lambda t: t[0], reverse=True)

        if 55 * d >= deep_thresh:
            # Deep shared prefix: every valid merge in m_cap strictly lowers cost
            bins = []
            bin_rems = []
            for u, ids in pos_trees:
                a = u - d
                pos = bisect.bisect_left(bin_rems, (a, -1))
                if pos < len(bin_rems):
                    rem, idx = bin_rems.pop(pos)
                    b = bins[idx]
                    b[0] += a
                    b[1].extend(ids)
                    new_rem = rem - a
                    if new_rem > 0:
                        bisect.insort(bin_rems, (new_rem, idx))
                else:
                    idx = len(bins)
                    bins.append([a, list(ids)])
                    new_rem = cap - a
                    if new_rem > 0:
                        bisect.insort(bin_rems, (new_rem, idx))
            return [[d + b[0], b[1]] for b in bins]

        # Shallow prefix / root: pack toward closed-form optimal target u*(d)
        u_star = int(
            d + math.sqrt(d * d + (5.0 / 3.0) * m_cap * d + (2.0 / 15.0) * m_cap * m_cap) + 0.5
        )
        if u_star > m_cap:
            u_star = m_cap
        target_cap = u_star - d
        if target_cap < 1:
            target_cap = 1

        bins = []
        bin_rems = []
        for u, ids in pos_trees:
            a = u - d
            if a >= target_cap:
                bins.append([a, list(ids)])
                continue
            pos = bisect.bisect_left(bin_rems, (a, -1))
            if pos < len(bin_rems):
                rem, idx = bin_rems.pop(pos)
                b = bins[idx]
                b[0] += a
                b[1].extend(ids)
                new_rem = rem - a
                if new_rem > 0:
                    bisect.insort(bin_rems, (new_rem, idx))
            else:
                idx = len(bins)
                bins.append([a, list(ids)])
                new_rem = target_cap - a
                if new_rem > 0:
                    bisect.insort(bin_rems, (new_rem, idx))

        if len(bins) == 1:
            return [[d + bins[0][0], bins[0][1]]]

        # Exact cost-improving pairwise merge: delta_C < 0 <=> a0 * a1 < thresh(d)
        thresh = (5.0 * m_cap * d) / 6.0 + (m_cap * m_cap) / 15.0 + 0.5 * d * d
        heap = [(b[0], idx) for idx, b in enumerate(bins)]
        heapq.heapify(heap)
        alive = [True] * len(bins)
        while len(heap) >= 2:
            a0, i0 = heapq.heappop(heap)
            a1, i1 = heap[0]
            if a0 + a1 <= cap and a0 * a1 < thresh:
                heapq.heappop(heap)
                bins[i0][0] = a0 + a1
                bins[i0][1].extend(bins[i1][1])
                bins[i1][1] = []
                alive[i1] = False
                heapq.heappush(heap, (a0 + a1, i0))
            else:
                heapq.heappush(heap, (a0, i0))
                break

        res = [[d + bins[idx][0], bins[idx][1]] for idx, ok in enumerate(alive) if ok]

        # At root (d == 0), check if Worst-Fit Decreasing into K bins improves quadratic U^2 cost
        if d == 0 and len(res) >= 2 and len(res) < len(pos_trees):
            k_bins = len(res)
            w_heap = [(0, j) for j in range(k_bins)]
            heapq.heapify(w_heap)
            w_bins = [[] for _ in range(k_bins)]
            ok_wfd = True
            for u, ids in pos_trees:
                cur_u, j = w_heap[0]
                if cur_u + u <= m_cap:
                    heapq.heapreplace(w_heap, (cur_u + u, j))
                    w_bins[j].append(ids)
                else:
                    ok_wfd = False
                    break
            if ok_wfd:
                cost_res = sum(cost(b[0]) for b in res)
                cost_wfd = sum(cost(cur_u) for cur_u, _ in w_heap)
                if cost_wfd < cost_res - 1e-9:
                    new_res = []
                    for cur_u, j in w_heap:
                        merged_ids = []
                        for lst in w_bins[j]:
                            merged_ids.extend(lst)
                        new_res.append([cur_u, merged_ids])
                    return new_res

        return res

    # 2. Phase 1: O(N) bottom-up compressed prefix-trie packing via monotonic stack
    stack = [[0, []]]
    for i in range(n):
        if i > 0:
            cur_lcp = lcp[i]
            col = []
            while stack[-1][0] > cur_lcp:
                d, tr = stack.pop()
                if col:
                    tr.extend(col)
                col = pack_at_node(d, tr)
            if stack[-1][0] == cur_lcp:
                if col:
                    stack[-1][1].extend(col)
            else:
                stack.append([cur_lcp, col])
        li = lengths[i]
        t = [li, [i]]
        if li == stack[-1][0]:
            stack[-1][1].append(t)
        else:
            stack.append([li, [t]])

    col = []
    while len(stack) > 1:
        d, tr = stack.pop()
        if col:
            tr.extend(col)
        col = pack_at_node(d, tr)
    if col:
        stack[0][1].extend(col)
    trees = pack_at_node(0, stack[0][1])

    # 3. RMQ on lcp for O(1) / O(log N) exact cross-tree evaluation
    if n <= 4096:
        st = [lcp]
        step = 1
        while step < n:
            prev = st[-1]
            nxt = [a if a < b else b for a, b in zip(prev, prev[step:])]
            if not nxt:
                break
            st.append(nxt)
            step <<= 1

        def lcp_pair(i, j):
            if i > j:
                i, j = j, i
            d = j - i
            k = d.bit_length() - 1
            row = st[k]
            va = row[i + 1]
            vb = row[j + 1 - (1 << k)]
            return va if va < vb else vb
    else:
        seg = [0] * (2 * n)
        seg[n:] = lcp
        for idx in range(n - 1, 0, -1):
            va, vb = seg[idx << 1], seg[(idx << 1) | 1]
            seg[idx] = va if va < vb else vb

        def lcp_pair(i, j):
            if i > j:
                i, j = j, i
            l = i + 1 + n
            r = j + 1 + n
            res = m_cap + 1
            while l < r:
                if l & 1:
                    v = seg[l]
                    if v < res:
                        res = v
                    l += 1
                if r & 1:
                    r -= 1
                    v = seg[r]
                    if v < res:
                        res = v
                l >>= 1
                r >>= 1
            return res

    def exact_u(p_list):
        m = len(p_list)
        if m == 1:
            return lengths[p_list[0]]
        total = lengths[p_list[0]]
        prev = p_list[0]
        for k in range(1, m):
            cur = p_list[k]
            total += lengths[cur] - lcp_pair(prev, cur)
            prev = cur
        return total

    for t in trees:
        t[1].sort()
        t[0] = exact_u(t[1])

    # 4. Phase 2: Fast cross-tree 1-sequence cost-improving polish
    if len(trees) >= 2 and n >= 2:
        pos_tree = [0] * n
        for ti, t in enumerate(trees):
            for p in t[1]:
                pos_tree[p] = ti
        t_costs = [cost(t[0]) for t in trees]
        max_passes = 1 if n > 800 else 2
        for _ in range(max_passes):
            improved = False
            order_t = sorted(range(len(trees)), key=lambda i: trees[i][0], reverse=True)
            small_cands = sorted(
                (i for i in range(len(trees)) if trees[i][1]),
                key=lambda i: trees[i][0],
            )[:4]
            for ti in order_t:
                p_list = trees[ti][1]
                if not p_list:
                    continue
                k = 0
                kr_end = -1
                pl = -1
                pr = n
                while k < len(p_list):
                    m = len(p_list)
                    x = p_list[k]
                    if k == 0 or p_list[k - 1] < x - 1:
                        pl = x - 1
                    if k > kr_end:
                        kr_end = k
                        while kr_end + 1 < m and p_list[kr_end + 1] == p_list[kr_end] + 1:
                            kr_end += 1
                        pr = p_list[kr_end] + 1

                    u_from = trees[ti][0]
                    c_from = t_costs[ti]
                    if m == 1:
                        rem_u = u_from
                        c_from_after = 0.0
                    elif k == 0:
                        rem_u = lengths[x] - lcp_pair(x, p_list[1])
                        c_from_after = cost(u_from - rem_u)
                    elif k == m - 1:
                        rem_u = lengths[x] - lcp_pair(p_list[m - 2], x)
                        c_from_after = cost(u_from - rem_u)
                    else:
                        l1 = lcp_pair(p_list[k - 1], x)
                        l2 = lcp_pair(x, p_list[k + 1])
                        rem_u = lengths[x] - (l1 if l1 > l2 else l2)
                        c_from_after = cost(u_from - rem_u)

                    save = c_from - c_from_after
                    if save <= 1e-9:
                        k += 1
                        continue

                    cands = set()
                    if pl >= 0:
                        cands.add(pos_tree[pl])
                    if pr < n:
                        cands.add(pos_tree[pr])
                    for sc in small_cands:
                        if sc != ti:
                            cands.add(sc)

                    best_tj = -1
                    best_gain = 1e-7
                    best_new_u_to = 0
                    best_ins = 0
                    for tj in cands:
                        q_list = trees[tj][1]
                        if not q_list:
                            continue
                        u_to = trees[tj][0]
                        if u_to >= m_cap:
                            continue
                        ins = bisect.bisect_left(q_list, x)
                        if ins == 0:
                            add_u = lengths[x] - lcp_pair(x, q_list[0])
                        elif ins == len(q_list):
                            add_u = lengths[x] - lcp_pair(q_list[-1], x)
                        else:
                            la = lcp_pair(q_list[ins - 1], x)
                            lb = lcp_pair(x, q_list[ins])
                            add_u = lengths[x] - (la if la > lb else lb)
                        new_u_to = u_to + add_u
                        if new_u_to <= m_cap:
                            gain = save - (cost(new_u_to) - t_costs[tj])
                            if gain > best_gain:
                                best_gain = gain
                                best_tj = tj
                                best_new_u_to = new_u_to
                                best_ins = ins

                    if best_tj >= 0:
                        p_list.pop(k)
                        if kr_end >= k:
                            kr_end -= 1
                        trees[ti][0] = u_from - rem_u
                        t_costs[ti] = c_from_after
                        trees[best_tj][1].insert(best_ins, x)
                        trees[best_tj][0] = best_new_u_to
                        t_costs[best_tj] = cost(best_new_u_to)
                        pos_tree[x] = best_tj
                        improved = True
                    else:
                        k += 1
            if not improved:
                break
        trees = [t for t in trees if t[1]]

    if num_ranks == 1:
        return [(0, [order[p] for p in t[1]]) for t in trees]

    # 5. Phase 3: LPT + multi-neighborhood rank partitioning + bottleneck split/migrate
    t_costs = [cost(t[0]) for t in trees]
    rank_trees = [[] for _ in range(num_ranks)]
    rank_loads = [0.0] * num_ranks
    for ti in sorted(range(len(trees)), key=t_costs.__getitem__, reverse=True):
        r = min(range(num_ranks), key=rank_loads.__getitem__)
        rank_trees[r].append(ti)
        rank_loads[r] += t_costs[ti]

    def rebalance_ranks():
        num_t = len(t_costs)
        for _ in range(150):
            r_max = max(range(num_ranks), key=rank_loads.__getitem__)
            l_max = rank_loads[r_max]
            r_min = min(range(num_ranks), key=rank_loads.__getitem__)
            if l_max - rank_loads[r_min] <= 1e-7:
                break

            best_move = None
            best_score = (l_max - 1e-7, 0.0)
            for ti in rank_trees[r_max]:
                c = t_costs[ti]
                new_max_side = l_max - c
                for r in range(num_ranks):
                    if r == r_max:
                        continue
                    lr = rank_loads[r]
                    new_dst_side = lr + c
                    if new_dst_side < l_max - 1e-7:
                        pair_max = new_max_side if new_max_side > new_dst_side else new_dst_side
                        dsq = (
                            new_max_side * new_max_side
                            + new_dst_side * new_dst_side
                            - l_max * l_max
                            - lr * lr
                        )
                        sc = (pair_max, dsq)
                        if sc < best_score:
                            best_score = sc
                            best_move = (ti, r, c)
            if best_move is not None:
                ti, r, c = best_move
                rank_trees[r_max].remove(ti)
                rank_trees[r].append(ti)
                rank_loads[r_max] -= c
                rank_loads[r] += c
                continue

            best_swap = None
            best_score = (l_max - 1e-7, 0.0)
            if len(rank_trees[r_max]) * num_t <= 5000:
                dst_ranks = [r for r in range(num_ranks) if r != r_max and rank_loads[r] < l_max - 1e-7]
            else:
                dst_ranks = sorted(
                    (r for r in range(num_ranks) if r != r_max and rank_loads[r] < l_max - 1e-7),
                    key=rank_loads.__getitem__,
                )[:4]
            for ti in rank_trees[r_max]:
                ci = t_costs[ti]
                for r in dst_ranks:
                    lr = rank_loads[r]
                    for tj in rank_trees[r]:
                        d = ci - t_costs[tj]
                        if d > 1e-7 and lr + d < l_max - 1e-7:
                            na = l_max - d
                            nb = lr + d
                            pair_max = na if na > nb else nb
                            dsq = na * na + nb * nb - l_max * l_max - lr * lr
                            sc = (pair_max, dsq)
                            if sc < best_score:
                                best_score = sc
                                best_swap = (ti, tj, r, d)
            if best_swap is not None:
                ti, tj, r, d = best_swap
                rank_trees[r_max].remove(ti)
                rank_trees[r].remove(tj)
                rank_trees[r_max].append(tj)
                rank_trees[r].append(ti)
                rank_loads[r_max] -= d
                rank_loads[r] += d
                continue

            if num_t <= 120:
                best_21 = None
                best_score = (l_max - 1e-7, 0.0)
                for r in dst_ranks:
                    rt = rank_trees[r]
                    if len(rt) < 2:
                        continue
                    lr = rank_loads[r]
                    small_r = sorted(rt, key=t_costs.__getitem__)[:10]
                    ns = len(small_r)
                    for ti in rank_trees[r_max]:
                        ci = t_costs[ti]
                        for a in range(ns):
                            ta = small_r[a]
                            ca = t_costs[ta]
                            if ca >= ci:
                                break
                            for b in range(a + 1, ns):
                                tb = small_r[b]
                                d = ci - (ca + t_costs[tb])
                                if d <= 1e-7:
                                    break
                                if lr + d < l_max - 1e-7:
                                    na = l_max - d
                                    nb = lr + d
                                    pair_max = na if na > nb else nb
                                    dsq = na * na + nb * nb - l_max * l_max - lr * lr
                                    sc = (pair_max, dsq)
                                    if sc < best_score:
                                        best_score = sc
                                        best_21 = (ti, ta, tb, r, d)
                if best_21 is not None:
                    ti, ta, tb, r, d = best_21
                    rank_trees[r_max].remove(ti)
                    rank_trees[r].remove(ta)
                    rank_trees[r].remove(tb)
                    rank_trees[r_max].append(ta)
                    rank_trees[r_max].append(tb)
                    rank_trees[r].append(ti)
                    rank_loads[r_max] -= d
                    rank_loads[r] += d
                    continue
            break

        for r in range(num_ranks):
            rank_loads[r] = sum(t_costs[idx] for idx in rank_trees[r])

    rebalance_ranks()

    best_makespan = max(rank_loads)
    best_rank_trees = [list(rt) for rt in rank_trees]
    best_tree_seqs = [list(t[1]) for t in trees]
    avg_load = sum(rank_loads) / num_ranks

    if best_makespan > avg_load * 1.003:
        tie_streak = 0
        for _ in range(16):
            r_max = max(range(num_ranks), key=rank_loads.__getitem__)
            l_max = rank_loads[r_max]
            r_min = min(range(num_ranks), key=rank_loads.__getitem__)
            l_min = rank_loads[r_min]
            if l_max - l_min <= 1e-6:
                break

            light_ranks = sorted(
                (r for r in range(num_ranks) if r != r_max),
                key=rank_loads.__getitem__,
            )[:3]

            best_score = (l_max - 1e-6, 1e18)
            kind = None
            payload = None

            for ti in rank_trees[r_max]:
                p_list = trees[ti][1]
                m = len(p_list)
                if m < 2:
                    continue
                u_i = trees[ti][0]
                c_i = t_costs[ti]

                k_step = 1 if m <= 64 else m // 32
                for k in range(0, m, k_step):
                    x = p_list[k]
                    if k == 0:
                        rem_u = lengths[x] - lcp_pair(x, p_list[1])
                    elif k == m - 1:
                        rem_u = lengths[x] - lcp_pair(p_list[m - 2], x)
                    else:
                        l1 = lcp_pair(p_list[k - 1], x)
                        l2 = lcp_pair(x, p_list[k + 1])
                        rem_u = lengths[x] - (l1 if l1 > l2 else l2)
                    new_u_i = u_i - rem_u
                    new_c_i = cost(new_u_i)
                    new_rmax = l_max - c_i + new_c_i
                    if new_rmax >= l_max - 1e-6:
                        continue
                    for r_dst in light_ranks:
                        l_dst = rank_loads[r_dst]
                        for tj in rank_trees[r_dst]:
                            u_j = trees[tj][0]
                            if u_j >= m_cap:
                                continue
                            q_list = trees[tj][1]
                            ins = bisect.bisect_left(q_list, x)
                            if ins == 0:
                                add_u = lengths[x] - lcp_pair(x, q_list[0])
                            elif ins == len(q_list):
                                add_u = lengths[x] - lcp_pair(q_list[-1], x)
                            else:
                                la = lcp_pair(q_list[ins - 1], x)
                                lb = lcp_pair(x, q_list[ins])
                                add_u = lengths[x] - (la if la > lb else lb)
                            new_u_j = u_j + add_u
                            if new_u_j <= m_cap:
                                new_c_j = cost(new_u_j)
                                new_rdst = l_dst - t_costs[tj] + new_c_j
                                pair_max = new_rmax if new_rmax > new_rdst else new_rdst
                                dw = (new_c_i + new_c_j) - (c_i + t_costs[tj])
                                sc = (pair_max, dw)
                                if sc < best_score:
                                    best_score = sc
                                    kind = 0
                                    payload = (ti, k, new_u_i, new_c_i, tj, ins, new_u_j, new_c_j)

                pref_u = [0] * (m + 1)
                pref_u[1] = lengths[p_list[0]]
                for k in range(1, m):
                    pref_u[k + 1] = pref_u[k] + lengths[p_list[k]] - lcp_pair(p_list[k - 1], p_list[k])
                c_step = 1 if m <= 64 else m // 64
                for c in range(1, m, c_step):
                    u_l = pref_u[c]
                    u_r = lengths[p_list[c]] + (pref_u[m] - pref_u[c + 1])
                    c_l = cost(u_l)
                    c_r = cost(u_r)
                    dw = c_l + c_r - c_i

                    p1 = l_max - c_i + c_l
                    p2 = l_min + c_r
                    pm = p1 if p1 > p2 else p2
                    sc = (pm, dw)
                    if sc < best_score:
                        best_score = sc
                        kind = 1
                        payload = (ti, c, u_l, c_l, u_r, c_r, True)

                    p1 = l_max - c_i + c_r
                    p2 = l_min + c_l
                    pm = p1 if p1 > p2 else p2
                    sc = (pm, dw)
                    if sc < best_score:
                        best_score = sc
                        kind = 1
                        payload = (ti, c, u_l, c_l, u_r, c_r, False)

            if kind is None:
                break

            if kind == 0:
                ti, k, new_u_i, new_c_i, tj, ins, new_u_j, new_c_j = payload
                x = trees[ti][1].pop(k)
                trees[ti][0] = new_u_i
                t_costs[ti] = new_c_i
                trees[tj][1].insert(ins, x)
                trees[tj][0] = new_u_j
                t_costs[tj] = new_c_j
            else:
                ti, c, u_l, c_l, u_r, c_r, keep_left = payload
                p_list = trees[ti][1]
                left_list = p_list[:c]
                right_list = p_list[c:]
                new_ti = len(trees)
                if keep_left:
                    trees[ti] = [u_l, left_list]
                    t_costs[ti] = c_l
                    trees.append([u_r, right_list])
                    t_costs.append(c_r)
                else:
                    trees[ti] = [u_r, right_list]
                    t_costs[ti] = c_r
                    trees.append([u_l, left_list])
                    t_costs.append(c_l)
                rank_trees[r_min].append(new_ti)

            for r in range(num_ranks):
                rank_loads[r] = sum(t_costs[idx] for idx in rank_trees[r])
            rebalance_ranks()

            cur_makespan = max(rank_loads)
            if cur_makespan < best_makespan - 1e-7:
                best_makespan = cur_makespan
                best_rank_trees = [list(rt) for rt in rank_trees]
                best_tree_seqs = [list(t[1]) for t in trees]
                tie_streak = 0
            else:
                tie_streak += 1
                if tie_streak >= num_ranks:
                    break

    out = []
    for r in range(num_ranks):
        for ti in best_rank_trees[r]:
            seq_pos = best_tree_seqs[ti]
            if seq_pos:
                out.append((r, [order[p] for p in seq_pos]))
    return out
# EVOLVE-BLOCK-END
