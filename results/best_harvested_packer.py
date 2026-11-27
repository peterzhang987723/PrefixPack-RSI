# EVOLVE-BLOCK-START
from bisect import bisect_left


def pack_prefix_trees(sequences, max_tokens_per_tree, num_ranks):
    """Prefix-aware dynamic sequence packing and rank scheduling."""
    n = len(sequences)
    if n == 0:
        return []
    M = max_tokens_per_tree
    R = num_ranks
    inv_M_06 = 0.6 / M
    base_c = 0.08 * M

    def cost_u(u):
        return base_c + u + inv_M_06 * u * u

    # Sort lexicographically and deduplicate identical sequences (0 merge cost)
    order = sorted(range(n), key=sequences.__getitem__)
    u_seqs = []
    u_lens = []
    u_ids = []
    prev_seq = None
    for idx in order:
        seq = sequences[idx]
        if prev_seq is not None and seq == prev_seq:
            u_ids[-1].append(idx)
        else:
            u_seqs.append(seq)
            u_lens.append(len(seq))
            u_ids.append([idx])
            prev_seq = seq

    m = len(u_seqs)
    if m == 1:
        return [(0, list(range(n)))]

    # Fast exact adjacent LCP via exponential + binary slice search
    k_len = m - 1
    adj_lcp = [0] * k_len
    for i in range(k_len):
        a = u_seqs[i]
        b = u_seqs[i + 1]
        la = u_lens[i]
        lb = u_lens[i + 1]
        ml = la if la < lb else lb
        if ml == 0 or a[0] != b[0]:
            continue
        if a[ml - 1] == b[ml - 1] and a[:ml] == b[:ml]:
            adj_lcp[i] = ml
            continue
        lo = 1
        step = 8
        while lo + step <= ml and a[lo : lo + step] == b[lo : lo + step]:
            lo += step
            step <<= 1
        hi = lo + step
        if hi > ml:
            hi = ml
        while hi - lo > 8:
            mid = (lo + hi) >> 1
            if a[lo:mid] == b[lo:mid]:
                lo = mid
            else:
                hi = mid
        while lo < hi and a[lo] == b[lo]:
            lo += 1
        adj_lcp[i] = lo

    # O(1) RMQ Sparse Table over adj_lcp
    st = [adj_lcp]
    step = 1
    while step < k_len:
        prev = st[-1]
        limit = k_len - step
        st.append(list(map(min, prev[:limit], prev[step:])))
        step <<= 1

    def lcp_pair(p, q):
        d = q - p
        k = d.bit_length() - 1
        row = st[k]
        a = row[p]
        b = row[q - (1 << k)]
        return a if a < b else b

    def delta_add(items, x):
        pos = bisect_left(items, x)
        best = 0
        if pos > 0:
            best = lcp_pair(items[pos - 1], x)
        if pos < len(items):
            r_lcp = lcp_pair(x, items[pos])
            if r_lcp > best:
                best = r_lcp
        return u_lens[x] - best

    def delta_remove(items, pos):
        n_it = len(items)
        if n_it == 1:
            return -u_lens[items[0]]
        x = items[pos]
        best = 0
        if pos > 0:
            best = lcp_pair(items[pos - 1], x)
        if pos + 1 < n_it:
            r_lcp = lcp_pair(x, items[pos + 1])
            if r_lcp > best:
                best = r_lcp
        return -(u_lens[x] - best)

    def merged_u(a, b, ua, ub):
        if a[-1] < b[0]:
            return ua + ub - lcp_pair(a[-1], b[0])
        if b[-1] < a[0]:
            return ua + ub - lcp_pair(b[-1], a[0])
        i = 0
        j = 0
        na = len(a)
        nb = len(b)
        if a[0] < b[0]:
            prev = a[0]
            i = 1
        else:
            prev = b[0]
            j = 1
        u = u_lens[prev]
        while i < na and j < nb:
            if a[i] < b[j]:
                cur = a[i]
                i += 1
            else:
                cur = b[j]
                j += 1
            u += u_lens[cur] - lcp_pair(prev, cur)
            if u > M:
                return u
            prev = cur
        while i < na:
            cur = a[i]
            i += 1
            u += u_lens[cur] - lcp_pair(prev, cur)
            if u > M:
                return u
            prev = cur
        while j < nb:
            cur = b[j]
            j += 1
            u += u_lens[cur] - lcp_pair(prev, cur)
            if u > M:
                return u
            prev = cur
        return u

    def pack_at_depth(d, chunks, closed_trees, mode):
        if not chunks:
            return []
        if len(chunks) == 1:
            if d == 0:
                closed_trees.append(chunks[0])
                return []
            return chunks

        zero_ids = []
        pos = []
        for u, ids in chunks:
            if u == d:
                zero_ids.extend(ids)
            else:
                pos.append((u - d, ids))

        if not pos:
            res = [d, zero_ids]
            if d == 0:
                closed_trees.append(res)
                return []
            return [res]

        if zero_ids:
            min_idx = 0
            min_e = pos[0][0]
            for idx in range(1, len(pos)):
                if pos[idx][0] < min_e:
                    min_e = pos[idx][0]
                    min_idx = idx
            pos[min_idx][1].extend(zero_ids)

        if len(pos) == 1:
            res = [d + pos[0][0], pos[0][1]]
            if d == 0:
                closed_trees.append(res)
                return []
            return [res]

        pos.sort(key=lambda x: x[0], reverse=True)
        cap = M - d
        total_e = 0
        for e, _ in pos:
            total_e += e

        if mode == 1 and d > 0:
            # FFD mode: pack full bins at d > 0, return smallest residual upward
            if total_e <= cap:
                # Check if 1 bin beats splitting into 2 balanced bins
                c1 = cost_u(d + total_e)
                b0, b1 = 0, 0
                for e, _ in pos:
                    if b0 <= b1:
                        b0 += e
                    else:
                        b1 += e
                if c1 <= cost_u(d + b0) + cost_u(d + b1):
                    all_ids = []
                    for _, ids in pos:
                        all_ids.extend(ids)
                    return [[d + total_e, all_ids]]
            bin_loads = []
            bin_ids = []
            for e, ids in pos:
                placed = False
                for b in range(len(bin_loads)):
                    if bin_loads[b] + e <= cap:
                        bin_loads[b] += e
                        bin_ids[b].extend(ids)
                        placed = True
                        break
                if not placed:
                    bin_loads.append(e)
                    bin_ids.append(list(ids))
            min_b = 0
            min_l = bin_loads[0]
            for b in range(1, len(bin_loads)):
                if bin_loads[b] < min_l:
                    min_l = bin_loads[b]
                    min_b = b
            for b in range(len(bin_loads)):
                if b != min_b:
                    closed_trees.append([d + bin_loads[b], bin_ids[b]])
            return [[d + bin_loads[min_b], bin_ids[min_b]]]

        # WFD cost-optimal bin count search
        b_min = (total_e + cap - 1) // cap
        if b_min < 1:
            b_min = 1
        max_b = b_min + 6
        if max_b > len(pos):
            max_b = len(pos)

        best_cost = 1e30
        best_loads = None
        best_ids = None

        for b_cnt in range(b_min, max_b + 1):
            loads = [0] * b_cnt
            bids = [[] for _ in range(b_cnt)]
            ok = True
            for e, ids in pos:
                best_b = -1
                best_l = cap + 1
                for b in range(b_cnt):
                    l = loads[b]
                    if l + e <= cap and l < best_l:
                        best_l = l
                        best_b = b
                if best_b == -1:
                    ok = False
                    break
                loads[best_b] += e
                bids[best_b].extend(ids)
            if not ok:
                continue
            cur_cost = 0.0
            for l in loads:
                if l > 0:
                    cur_cost += cost_u(d + l)
            if cur_cost < best_cost:
                best_cost = cur_cost
                best_loads = loads
                best_ids = bids
            else:
                break

        if best_loads is None:
            # FFD fallback
            best_loads = []
            best_ids = []
            for e, ids in pos:
                placed = False
                for b in range(len(best_loads)):
                    if best_loads[b] + e <= cap:
                        best_loads[b] += e
                        best_ids[b].extend(ids)
                        placed = True
                        break
                if not placed:
                    best_loads.append(e)
                    best_ids.append(list(ids))

        if d == 0:
            for b in range(len(best_loads)):
                if best_loads[b] > 0:
                    closed_trees.append([best_loads[b], best_ids[b]])
            return []

        non_empty = [b for b in range(len(best_loads)) if best_loads[b] > 0]
        if len(non_empty) == 1:
            b = non_empty[0]
            return [[d + best_loads[b], best_ids[b]]]

        min_b = non_empty[0]
        min_l = best_loads[min_b]
        for b in non_empty[1:]:
            if best_loads[b] < min_l:
                min_l = best_loads[b]
                min_b = b
        for b in non_empty:
            if b != min_b:
                closed_trees.append([d + best_loads[b], best_ids[b]])
        return [[d + best_loads[min_b], best_ids[min_b]]]

    def build_trie_pack(mode):
        closed_trees = []
        stack = [[0, []]]
        for i in range(m):
            cur_chunk = [u_lens[i], [i]]
            h_out = adj_lcp[i] if i < k_len else 0
            top_d = stack[-1][0]
            if h_out > top_d:
                stack.append([h_out, [cur_chunk]])
            elif h_out == top_d:
                stack[-1][1].append(cur_chunk)
            else:
                stack[-1][1].append(cur_chunk)
                while stack[-1][0] > h_out:
                    d_pop, chunks_pop = stack.pop()
                    open_c = pack_at_depth(d_pop, chunks_pop, closed_trees, mode)
                    if stack[-1][0] >= h_out:
                        stack[-1][1].extend(open_c)
                    else:
                        stack.append([h_out, open_c])
                        break
        pack_at_depth(0, stack[0][1], closed_trees, mode)
        for t in closed_trees:
            t[1].sort()
        return closed_trees

    def build_contiguous_dp():
        pref = [0] * (m + 1)
        pref[1] = u_lens[0]
        for i in range(1, m):
            pref[i + 1] = pref[i] + u_lens[i] - adj_lcp[i - 1]
        inf = 1e30
        dp = [inf] * (m + 1)
        parent = [0] * (m + 1)
        dp[0] = 0.0
        max_span = 200 if m <= 1200 else 80
        for r in range(m):
            r1 = r + 1
            pr1 = pref[r1]
            best_val = inf
            best_l = r
            l_min = r - max_span
            if l_min < 0:
                l_min = 0
            for l in range(r, l_min - 1, -1):
                u = pr1 - pref[l] + (adj_lcp[l - 1] if l > 0 else 0)
                if u > M:
                    break
                cand = dp[l] + cost_u(u)
                if cand < best_val:
                    best_val = cand
                    best_l = l
            dp[r1] = best_val
            parent[r1] = best_l
        trees = []
        cur = m
        while cur > 0:
            l = parent[cur]
            u = pref[cur] - pref[l] + (adj_lcp[l - 1] if l > 0 else 0)
            trees.append([u, list(range(l, cur))])
            cur = l
        trees.reverse()
        return trees

    def refine_trees(trees):
        def merge_pass(tr_list):
            changed = True
            while changed:
                changed = False
                k = len(tr_list)
                if k <= 1:
                    break
                if k <= 140:
                    best_gain = 1e-9
                    best_pair = None
                    best_u = 0
                    for i in range(k):
                        ui, ai = tr_list[i]
                        ci = cost_u(ui)
                        for j in range(i + 1, k):
                            uj, aj = tr_list[j]
                            um = merged_u(ai, aj, ui, uj)
                            if um <= M:
                                gain = ci + cost_u(uj) - cost_u(um)
                                if gain > best_gain:
                                    best_gain = gain
                                    best_pair = (i, j)
                                    best_u = um
                    if best_pair is not None:
                        i, j = best_pair
                        # Merge sorted lists
                        ai = tr_list[i][1]
                        aj = tr_list[j][1]
                        merged_items = sorted(ai + aj)
                        tr_list[i] = [best_u, merged_items]
                        tr_list.pop(j)
                        changed = True
                else:
                    # Large K: check neighbor window + smallest U
                    order_k = sorted(range(k), key=lambda idx: tr_list[idx][1][0])
                    small_k = sorted(range(k), key=lambda idx: tr_list[idx][0])[:8]
                    best_gain = 1e-9
                    best_pair = None
                    best_u = 0
                    for pos_i in range(k):
                        i = order_k[pos_i]
                        ui, ai = tr_list[i]
                        ci = cost_u(ui)
                        cands = set(small_k)
                        end_w = pos_i + 16
                        if end_w > k:
                            end_w = k
                        for pos_j in range(pos_i + 1, end_w):
                            cands.add(order_k[pos_j])
                        for j in cands:
                            if j <= i:
                                continue
                            uj, aj = tr_list[j]
                            um = merged_u(ai, aj, ui, uj)
                            if um <= M:
                                gain = ci + cost_u(uj) - cost_u(um)
                                if gain > best_gain:
                                    best_gain = gain
                                    best_pair = (i, j)
                                    best_u = um
                    if best_pair is not None:
                        i, j = best_pair
                        tr_list[i] = [best_u, sorted(tr_list[i][1] + tr_list[j][1])]
                        tr_list.pop(j)
                        changed = True
            return tr_list

        def split_pass(tr_list):
            out = []
            for t in tr_list:
                u_t, items = t
                k = len(items)
                if k < 2:
                    out.append(t)
                    continue
                pref_u = [0] * k
                u = u_lens[items[0]]
                pref_u[0] = u
                prev = items[0]
                for j in range(1, k):
                    cur = items[j]
                    u += u_lens[cur] - lcp_pair(prev, cur)
                    pref_u[j] = u
                    prev = cur
                c_orig = cost_u(u_t)
                best_j = -1
                best_cost = c_orig - 1e-9
                best_ul = 0
                best_ur = 0
                ur = u_lens[items[k - 1]]
                for j in range(k - 1, 0, -1):
                    ul = pref_u[j - 1]
                    c_split = cost_u(ul) + cost_u(ur)
                    if c_split < best_cost:
                        best_cost = c_split
                        best_j = j
                        best_ul = ul
                        best_ur = ur
                    ur += u_lens[items[j - 1]] - lcp_pair(items[j - 1], items[j])
                if best_j != -1:
                    out.append([best_ul, items[:best_j]])
                    out.append([best_ur, items[best_j:]])
                else:
                    out.append(t)
            return out

        trees = merge_pass(trees)
        trees = split_pass(trees)

        # Sequence moves across neighboring/smallest trees
        item_to_tree = [0] * m
        for ti, (_, items) in enumerate(trees):
            for x in items:
                item_to_tree[x] = ti

        for _ in range(2):
            moved = False
            k = len(trees)
            if k <= 1:
                break
            # Find two smallest active trees
            def get_two_mins():
                m1 = -1
                m2 = -1
                u1 = M + 1
                u2 = M + 1
                for ti, (ut, it) in enumerate(trees):
                    if not it:
                        continue
                    if ut < u1:
                        u2 = u1
                        m2 = m1
                        u1 = ut
                        m1 = ti
                    elif ut < u2:
                        u2 = ut
                        m2 = ti
                return m1, m2

            t_min1, t_min2 = get_two_mins()
            for x in range(m):
                ta = item_to_tree[x]
                ua, ita = trees[ta]
                if not ita:
                    continue
                pos = bisect_left(ita, x)
                d_rem = delta_remove(ita, pos)
                ua_new = ua + d_rem
                ca_old = cost_u(ua)
                ca_new = 0.0 if ua_new == 0 else cost_u(ua_new)
                gain_a = ca_old - ca_new

                cands = []
                if x > 0:
                    cands.append(item_to_tree[x - 1])
                if x + 1 < m:
                    cands.append(item_to_tree[x + 1])
                if x > 1:
                    cands.append(item_to_tree[x - 2])
                if x + 2 < m:
                    cands.append(item_to_tree[x + 2])
                if t_min1 >= 0:
                    cands.append(t_min1)
                if t_min2 >= 0:
                    cands.append(t_min2)

                best_tb = -1
                best_net = 1e-9
                best_ub_new = 0
                seen = set()
                for tb in cands:
                    if tb == ta or tb in seen:
                        continue
                    seen.add(tb)
                    ub, itb = trees[tb]
                    if not itb:
                        continue
                    d_add = delta_add(itb, x)
                    ub_new = ub + d_add
                    if ub_new <= M:
                        loss_b = cost_u(ub_new) - cost_u(ub)
                        net = gain_a - loss_b
                        if net > best_net:
                            best_net = net
                            best_tb = tb
                            best_ub_new = ub_new

                if best_tb != -1:
                    ita.pop(pos)
                    trees[ta][0] = ua_new
                    itb = trees[best_tb][1]
                    ins = bisect_left(itb, x)
                    itb.insert(ins, x)
                    trees[best_tb][0] = best_ub_new
                    item_to_tree[x] = best_tb
                    moved = True
                    if not ita or ta == t_min1 or ta == t_min2 or best_tb == t_min1 or best_tb == t_min2 or ua_new < trees[t_min2][0]:
                        t_min1, t_min2 = get_two_mins()

            if not moved:
                break
            trees = [t for t in trees if t[1]]
            for ti, (_, items) in enumerate(trees):
                for x in items:
                    item_to_tree[x] = ti

        trees = merge_pass(trees)
        trees = split_pass(trees)
        return trees

    def schedule_ranks(trees, init_assign=None):
        k = len(trees)
        costs = [cost_u(t[0]) for t in trees]
        if R == 1:
            return [0] * k, sum(costs)

        if init_assign is None:
            assign = [0] * k
            rank_loads = [0.0] * R
            rank_trees = [[] for _ in range(R)]
            t_order = sorted(range(k), key=costs.__getitem__, reverse=True)
            for ti in t_order:
                r_min = 0
                l_min = rank_loads[0]
                for r in range(1, R):
                    if rank_loads[r] < l_min:
                        l_min = rank_loads[r]
                        r_min = r
                assign[ti] = r_min
                rank_loads[r_min] += costs[ti]
                rank_trees[r_min].append(ti)
        else:
            assign = list(init_assign)
            rank_loads = [0.0] * R
            rank_trees = [[] for _ in range(R)]
            for ti, r in enumerate(assign):
                rank_loads[r] += costs[ti]
                rank_trees[r].append(ti)

        for _ in range(120):
            r_max = 0
            l_max = rank_loads[0]
            r_min = 0
            l_min = rank_loads[0]
            for r in range(1, R):
                lr = rank_loads[r]
                if lr > l_max:
                    l_max = lr
                    r_max = r
                if lr < l_min:
                    l_min = lr
                    r_min = r
            if l_max - l_min < 1e-6:
                break

            improved = False
            max_list = rank_trees[r_max]

            # 1) Try moving a tree from r_max to r_min
            best_t = -1
            best_new = l_max - 1e-9
            for idx_m, t1 in enumerate(max_list):
                c1 = costs[t1]
                nl_max = l_max - c1
                nl_min = l_min + c1
                cand = nl_max if nl_max > nl_min else nl_min
                if cand < best_new:
                    best_new = cand
                    best_t = idx_m
            if best_t != -1:
                t1 = max_list.pop(best_t)
                rank_trees[r_min].append(t1)
                assign[t1] = r_min
                rank_loads[r_max] -= costs[t1]
                rank_loads[r_min] += costs[t1]
                continue

            # 2) Try 1-for-1 swap between r_max and any other rank
            best_swap = None
            best_new = l_max - 1e-9
            for idx1, t1 in enumerate(max_list):
                c1 = costs[t1]
                for r in range(R):
                    if r == r_max:
                        continue
                    lr = rank_loads[r]
                    if lr >= l_max - 1e-9:
                        continue
                    for idx2, t2 in enumerate(rank_trees[r]):
                        c2 = costs[t2]
                        if c1 <= c2:
                            continue
                        diff = c1 - c2
                        nl_max = l_max - diff
                        nl_r = lr + diff
                        cand = nl_max if nl_max > nl_r else nl_r
                        if cand < best_new:
                            best_new = cand
                            best_swap = (idx1, r, idx2)
            if best_swap is not None:
                idx1, r, idx2 = best_swap
                t1 = max_list[idx1]
                t2 = rank_trees[r][idx2]
                max_list[idx1] = t2
                rank_trees[r][idx2] = t1
                assign[t1] = r
                assign[t2] = r_max
                diff = costs[t1] - costs[t2]
                rank_loads[r_max] -= diff
                rank_loads[r] += diff
                continue

            # 3) Try 2-for-1 or 1-for-2 swap between r_max and r_min
            min_list = rank_trees[r_min]
            if len(max_list) <= 16 and len(min_list) <= 16:
                # 1 from r_max vs 2 from r_min
                n_min = len(min_list)
                n_max = len(max_list)
                best_21 = None
                best_new = l_max - 1e-9
                for idx1 in range(n_max):
                    t1 = max_list[idx1]
                    c1 = costs[t1]
                    for ia in range(n_min):
                        ta = min_list[ia]
                        ca = costs[ta]
                        for ib in range(ia + 1, n_min):
                            tb = min_list[ib]
                            diff = c1 - (ca + costs[tb])
                            if diff <= 0.0:
                                continue
                            nl_max = l_max - diff
                            nl_min = l_min + diff
                            cand = nl_max if nl_max > nl_min else nl_min
                            if cand < best_new:
                                best_new = cand
                                best_21 = (idx1, ia, ib)
                if best_21 is not None:
                    idx1, ia, ib = best_21
                    t1 = max_list.pop(idx1)
                    tb = min_list.pop(ib)
                    ta = min_list.pop(ia)
                    max_list.append(ta)
                    max_list.append(tb)
                    min_list.append(t1)
                    assign[t1] = r_min
                    assign[ta] = r_max
                    assign[tb] = r_max
                    diff = costs[t1] - (costs[ta] + costs[tb])
                    rank_loads[r_max] -= diff
                    rank_loads[r_min] += diff
                    improved = True

                if not improved:
                    # 2 from r_max vs 1 from r_min
                    best_12 = None
                    best_new = l_max - 1e-9
                    for ia in range(n_max):
                        ta = max_list[ia]
                        ca = costs[ta]
                        for ib in range(ia + 1, n_max):
                            tb = max_list[ib]
                            cab = ca + costs[tb]
                            for idx2 in range(n_min):
                                t2 = min_list[idx2]
                                diff = cab - costs[t2]
                                if diff <= 0.0:
                                    continue
                                nl_max = l_max - diff
                                nl_min = l_min + diff
                                cand = nl_max if nl_max > nl_min else nl_min
                                if cand < best_new:
                                    best_new = cand
                                    best_12 = (ia, ib, idx2)
                    if best_12 is not None:
                        ia, ib, idx2 = best_12
                        tb = max_list.pop(ib)
                        ta = max_list.pop(ia)
                        t2 = min_list.pop(idx2)
                        max_list.append(t2)
                        min_list.append(ta)
                        min_list.append(tb)
                        assign[t2] = r_max
                        assign[ta] = r_min
                        assign[tb] = r_min
                        diff = costs[ta] + costs[tb] - costs[t2]
                        rank_loads[r_max] -= diff
                        rank_loads[r_min] += diff
                        improved = True

            if not improved:
                break

        return assign, max(rank_loads)

    def straggler_optimize(trees, assign, t_gpu):
        if R == 1:
            return trees, assign, t_gpu
        cur_trees = [[t[0], list(t[1])] for t in trees]
        cur_assign = list(assign)
        best_tgpu = t_gpu
        best_trees = [[t[0], list(t[1])] for t in trees]
        best_assign = list(assign)

        max_iters = min(2 * R, 16)
        for _ in range(max_iters):
            rank_loads = [0.0] * R
            rank_trees = [[] for _ in range(R)]
            for ti, r in enumerate(cur_assign):
                c = cost_u(cur_trees[ti][0])
                rank_loads[r] += c
                rank_trees[r].append(ti)

            r_max = 0
            l_max = rank_loads[0]
            r_min = 0
            l_min = rank_loads[0]
            for r in range(1, R):
                lr = rank_loads[r]
                if lr > l_max:
                    l_max = lr
                    r_max = r
                if lr < l_min:
                    l_min = lr
                    r_min = r

            if l_max - l_min < 0.005 * l_max:
                break

            best_op = None
            best_pair_max = l_max - 1e-6

            # Try splitting a tree on r_max and placing half on r_min
            for ti in rank_trees[r_max]:
                ut, items = cur_trees[ti]
                kt = len(items)
                if kt < 2:
                    continue
                ct = cost_u(ut)
                pref_u = [0] * kt
                u = u_lens[items[0]]
                pref_u[0] = u
                prev = items[0]
                for j in range(1, kt):
                    cur = items[j]
                    u += u_lens[cur] - lcp_pair(prev, cur)
                    pref_u[j] = u
                    prev = cur
                ur = u_lens[items[kt - 1]]
                for j in range(kt - 1, 0, -1):
                    ul = pref_u[j - 1]
                    ca = cost_u(ul)
                    cb = cost_u(ur)
                    # Option 1: keep a on r_max, b on r_min
                    m1 = l_max - ct + ca
                    n1 = l_min + cb
                    p1 = m1 if m1 > n1 else n1
                    if p1 < best_pair_max:
                        best_pair_max = p1
                        best_op = ("split", ti, j, ul, ur, True)
                    # Option 2: keep b on r_max, a on r_min
                    m2 = l_max - ct + cb
                    n2 = l_min + ca
                    p2 = m2 if m2 > n2 else n2
                    if p2 < best_pair_max:
                        best_pair_max = p2
                        best_op = ("split", ti, j, ul, ur, False)
                    ur += u_lens[items[j - 1]] - lcp_pair(items[j - 1], items[j])

            # Try moving 1 sequence from a tree on r_max to a tree on r_min
            max_cands = rank_trees[r_max][:8]
            min_cands = rank_trees[r_min][:8]
            for t1 in max_cands:
                u1, it1 = cur_trees[t1]
                if len(it1) < 2:
                    continue
                c1 = cost_u(u1)
                for pos, x in enumerate(it1):
                    u1_new = u1 + delta_remove(it1, pos)
                    m1 = l_max - c1 + cost_u(u1_new)
                    if m1 >= best_pair_max:
                        continue
                    for t2 in min_cands:
                        u2, it2 = cur_trees[t2]
                        u2_new = u2 + delta_add(it2, x)
                        if u2_new <= M:
                            n2 = l_min - cost_u(u2) + cost_u(u2_new)
                            p = m1 if m1 > n2 else n2
                            if p < best_pair_max:
                                best_pair_max = p
                                best_op = ("move", t1, pos, x, u1_new, t2, u2_new)

            if best_op is None:
                break

            if best_op[0] == "split":
                _, ti, j, ul, ur, keep_left = best_op
                items = cur_trees[ti][1]
                left_items = items[:j]
                right_items = items[j:]
                if keep_left:
                    cur_trees[ti] = [ul, left_items]
                    cur_trees.append([ur, right_items])
                else:
                    cur_trees[ti] = [ur, right_items]
                    cur_trees.append([ul, left_items])
                cur_assign.append(r_min)
            else:
                _, t1, pos, x, u1_new, t2, u2_new = best_op
                cur_trees[t1][1].pop(pos)
                cur_trees[t1][0] = u1_new
                it2 = cur_trees[t2][1]
                it2.insert(bisect_left(it2, x), x)
                cur_trees[t2][0] = u2_new

            a1, g1 = schedule_ranks(cur_trees, cur_assign)
            a2, g2 = schedule_ranks(cur_trees, None)
            if g2 < g1:
                cur_assign, cur_g = a2, g2
            else:
                cur_assign, cur_g = a1, g1

            if cur_g < best_tgpu - 1e-9:
                best_tgpu = cur_g
                best_trees = [[t[0], list(t[1])] for t in cur_trees]
                best_assign = list(cur_assign)

        return best_trees, best_assign, best_tgpu

    # Generate diverse initial packings, refine, and pick lowest makespan T_GPU
    raw_candidates = [
        build_trie_pack(0),
        build_trie_pack(1),
        build_contiguous_dp(),
    ]

    best_final_tgpu = 1e30
    best_final_trees = None
    best_final_assign = None
    seen_sigs = set()

    for raw in raw_candidates:
        sig = tuple(sorted(tuple(t[1]) for t in raw))
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        refined = refine_trees(raw)
        assign, t_gpu = schedule_ranks(refined)
        opt_trees, opt_assign, opt_tgpu = straggler_optimize(refined, assign, t_gpu)
        if opt_tgpu < best_final_tgpu:
            best_final_tgpu = opt_tgpu
            best_final_trees = opt_trees
            best_final_assign = opt_assign

    res = []
    for ti, (_, items) in enumerate(best_final_trees):
        r = best_final_assign[ti]
        seq_ids = []
        for it in items:
            seq_ids.extend(u_ids[it])
        res.append((r, seq_ids))
    return res
# EVOLVE-BLOCK-END
