# EVOLVE-BLOCK-START
import bisect
import heapq


def _lcp_mergesort(sequences):
    """LCP-aware mergesort returning (lex_order_indices, adjacent_lcp)."""
    n = len(sequences)
    if n == 0:
        return [], []
    if n == 1:
        return [0], [0]

    def sort_range(lo, hi):
        size = hi - lo
        if size == 1:
            return [(lo, 0)]
        if size == 2:
            a = sequences[lo]
            b = sequences[lo + 1]
            la = len(a)
            lb = len(b)
            lim = la if la < lb else lb
            k = 0
            if lim > 0 and a[0] == b[0]:
                k = 1
                step = 8
                while k < lim:
                    end = k + step
                    if end > lim:
                        end = lim
                    if a[k:end] == b[k:end]:
                        k = end
                        step <<= 1
                    else:
                        l2, h2 = k, end
                        while l2 < h2:
                            m2 = (l2 + h2 + 1) >> 1
                            if a[l2:m2] == b[l2:m2]:
                                l2 = m2
                            else:
                                h2 = m2 - 1
                        k = l2
                        break
            if k == lim:
                a_lt = la <= lb
            else:
                a_lt = a[k] < b[k]
            if a_lt:
                return [(lo, 0), (lo + 1, k)]
            return [(lo + 1, 0), (lo, k)]

        mid = (lo + hi) >> 1
        left = sort_range(lo, mid)
        right = sort_range(mid, hi)
        nL = len(left)
        nR = len(right)
        out = []
        out_append = out.append

        ia = left[0][0]
        ib = right[0][0]
        a = sequences[ia]
        b = sequences[ib]
        la_len = len(a)
        lb_len = len(b)
        lim = la_len if la_len < lb_len else lb_len
        c = 0
        if lim > 0 and a[0] == b[0]:
            c = 1
            step = 8
            while c < lim:
                end = c + step
                if end > lim:
                    end = lim
                if a[c:end] == b[c:end]:
                    c = end
                    step <<= 1
                else:
                    l2, h2 = c, end
                    while l2 < h2:
                        m2 = (l2 + h2 + 1) >> 1
                        if a[l2:m2] == b[l2:m2]:
                            l2 = m2
                        else:
                            h2 = m2 - 1
                    c = l2
                    break
        if c == lim:
            a_lt = (la_len < lb_len) or (la_len == lb_len and ia < ib)
        else:
            a_lt = a[c] < b[c]

        if a_lt:
            out_append((ia, 0))
            i = 1
            j = 0
            la = left[1][1] if 1 < nL else 0
            lb = c
        else:
            out_append((ib, 0))
            i = 0
            j = 1
            la = c
            lb = right[1][1] if 1 < nR else 0

        while i < nL and j < nR:
            if la > lb:
                out_append((left[i][0], la))
                i += 1
                if i < nL:
                    la = left[i][1]
            elif lb > la:
                out_append((right[j][0], lb))
                j += 1
                if j < nR:
                    lb = right[j][1]
            else:
                ia = left[i][0]
                ib = right[j][0]
                a = sequences[ia]
                b = sequences[ib]
                la_len = len(a)
                lb_len = len(b)
                lim = la_len if la_len < lb_len else lb_len
                c = la
                if c < lim and a[c] == b[c]:
                    c += 1
                    step = 8
                    while c < lim:
                        end = c + step
                        if end > lim:
                            end = lim
                        if a[c:end] == b[c:end]:
                            c = end
                            step <<= 1
                        else:
                            l2, h2 = c, end
                            while l2 < h2:
                                m2 = (l2 + h2 + 1) >> 1
                                if a[l2:m2] == b[l2:m2]:
                                    l2 = m2
                                else:
                                    h2 = m2 - 1
                            c = l2
                            break
                if c == lim:
                    a_lt = (la_len < lb_len) or (la_len == lb_len and ia < ib)
                else:
                    a_lt = a[c] < b[c]
                if a_lt:
                    out_append((ia, la))
                    i += 1
                    if i < nL:
                        la = left[i][1]
                    lb = c
                else:
                    out_append((ib, lb))
                    j += 1
                    if j < nR:
                        lb = right[j][1]
                    la = c

        if i < nL:
            out_append((left[i][0], la))
            if i + 1 < nL:
                out.extend(left[i + 1:])
        elif j < nR:
            out_append((right[j][0], lb))
            if j + 1 < nR:
                out.extend(right[j + 1:])
        return out

    res = sort_range(0, n)
    order = [idx for idx, _ in res]
    lcp = [v for _, v in res]
    return order, lcp


def pack_prefix_trees(sequences, max_tokens_per_tree, num_ranks):
    """Prefix-aware cost-optimal tree packing & makespan-driven multi-rank scheduler."""
    n = len(sequences)
    if n == 0:
        return []
    if n == 1:
        return [(0, [0])]

    M = max_tokens_per_tree
    R = num_ranks if num_ranks > 1 else 1
    quad = 0.6 / M
    launch = 0.08 * M

    def c_tree(u):
        return u + quad * u * u + launch

    # Phase 1: Fast LCP-aware lex sort + O(1) RMQ oracle on adjacent LCP
    order, lcp = _lcp_mergesort(sequences)
    lens = [len(sequences[idx]) for idx in order]

    lg = [0] * (n + 1)
    for i in range(2, n + 1):
        lg[i] = lg[i >> 1] + 1
    st = [lcp]
    k = 1
    while (1 << k) <= n:
        prev = st[k - 1]
        stride = 1 << (k - 1)
        st.append([a if a < b else b for a, b in zip(prev, prev[stride:])])
        k += 1

    def get_lcp(p1, p2):
        if p1 > p2:
            p1, p2 = p2, p1
        a = p1 + 1
        d = p2 - a + 1
        kk = lg[d]
        row = st[kk]
        va = row[a]
        vb = row[p2 - (1 << kk) + 1]
        return va if va < vb else vb

    def insert_delta_u(pos_list, p):
        m = len(pos_list)
        if m == 0:
            return 0, lens[p]
        idx = bisect.bisect_left(pos_list, p)
        ov = 0
        if idx > 0:
            v = get_lcp(pos_list[idx - 1], p)
            if v > ov:
                ov = v
        if idx < m:
            v = get_lcp(p, pos_list[idx])
            if v > ov:
                ov = v
        return idx, lens[p] - ov

    def remove_delta_u(pos_list, idx):
        m = len(pos_list)
        p = pos_list[idx]
        if m == 1:
            return lens[p]
        ov = 0
        if idx > 0:
            v = get_lcp(pos_list[idx - 1], p)
            if v > ov:
                ov = v
        if idx + 1 < m:
            v = get_lcp(p, pos_list[idx + 1])
            if v > ov:
                ov = v
        return lens[p] - ov

    def merged_u(p1, u1, p2, u2):
        if p1[-1] < p2[0]:
            return u1 + u2 - get_lcp(p1[-1], p2[0])
        if p2[-1] < p1[0]:
            return u1 + u2 - get_lcp(p2[-1], p1[0])
        i = 0
        j = 0
        n1 = len(p1)
        n2 = len(p2)
        if p1[0] < p2[0]:
            prev = p1[0]
            i = 1
        else:
            prev = p2[0]
            j = 1
        u = lens[prev]
        while i < n1 and j < n2:
            a = p1[i]
            b = p2[j]
            if a < b:
                u += lens[a] - get_lcp(prev, a)
                prev = a
                i += 1
            else:
                u += lens[b] - get_lcp(prev, b)
                prev = b
                j += 1
        while i < n1:
            a = p1[i]
            u += lens[a] - get_lcp(prev, a)
            prev = a
            i += 1
        while j < n2:
            b = p2[j]
            u += lens[b] - get_lcp(prev, b)
            prev = b
            j += 1
        return u

    def merge_sorted(p1, p2):
        if p1[-1] < p2[0]:
            return p1 + p2
        if p2[-1] < p1[0]:
            return p2 + p1
        return sorted(p1 + p2)

    # Build compressed LCP tree in O(N) using monotonic stack
    depths = [0]
    children = [[-1]]
    stk = [0]
    for p in range(1, n):
        d = lcp[p]
        while depths[stk[-1]] > d:
            stk.pop()
        top = stk[-1]
        if depths[top] < d:
            last = children[top].pop()
            nid = len(depths)
            depths.append(d)
            children.append([last, ~p])
            children[top].append(nid)
            stk.append(nid)
        else:
            children[top].append(~p)

    num_nodes = len(depths)
    post_order = []
    dfs_stk = [(0, False)]
    while dfs_stk:
        nid, vis = dfs_stk.pop()
        if vis:
            post_order.append(nid)
        else:
            dfs_stk.append((nid, True))
            for ch in children[nid]:
                if ch >= 0:
                    dfs_stk.append((ch, False))

    subtree_u = [0] * num_nodes
    for nid in post_order:
        d = depths[nid]
        u = d
        for ch in children[nid]:
            cu = lens[~ch] if ch < 0 else subtree_u[ch]
            u += cu - d
        subtree_u[nid] = u

    # Phase 2 builders
    def linear_dp(seq_pos_list, adj_lcp):
        m = len(seq_pos_list)
        plen = [0] * (m + 1)
        plcp = [0] * (m + 1)
        for i in range(m):
            plen[i + 1] = plen[i] + lens[seq_pos_list[i]]
            plcp[i + 1] = plcp[i] + adj_lcp[i]

        inf = float("inf")
        dp = [inf] * (m + 1)
        dp[0] = 0.0
        prev_cut = [0] * (m + 1)
        left = 0
        win = 48 if n <= 1500 else 32
        tail_w = 32 if n <= 1500 else 20

        for r in range(m):
            pr1 = plen[r + 1]
            lcpr1 = plcp[r + 1]
            while left < r and (pr1 - plen[left] - (lcpr1 - plcp[left + 1])) > M:
                left += 1
            best_cost = inf
            best_l = r
            if r - left <= win:
                for l in range(r, left - 1, -1):
                    u = pr1 - plen[l] - (lcpr1 - plcp[l + 1])
                    cost = dp[l] + (u + quad * u * u + launch)
                    if cost < best_cost:
                        best_cost = cost
                        best_l = l
            else:
                lim_tail = r - tail_w
                for l in range(r, lim_tail, -1):
                    u = pr1 - plen[l] - (lcpr1 - plcp[l + 1])
                    cost = dp[l] + (u + quad * u * u + launch)
                    if cost < best_cost:
                        best_cost = cost
                        best_l = l
                step = (lim_tail - left) // 16
                if step < 1:
                    step = 1
                l = left
                while l <= lim_tail:
                    u = pr1 - plen[l] - (lcpr1 - plcp[l + 1])
                    cost = dp[l] + (u + quad * u * u + launch)
                    if cost < best_cost:
                        best_cost = cost
                        best_l = l
                    l += step
            dp[r + 1] = best_cost
            prev_cut[r + 1] = best_l

        trees = []
        tree_us = []
        cur = m
        while cur > 0:
            l = prev_cut[cur]
            u = plen[cur] - plen[l] - (plcp[cur] - plcp[l + 1])
            trees.append(sorted(seq_pos_list[l:cur]))
            tree_us.append(u)
            cur = l
        trees.reverse()
        tree_us.reverse()
        return trees, tree_us

    def bottom_up_trie_pack():
        node_trees = [None] * num_nodes
        for nid in post_order:
            d = depths[nid]
            pool = []
            for ch in children[nid]:
                if ch < 0:
                    p = ~ch
                    pool.append(([p], lens[p]))
                else:
                    pool.extend(node_trees[ch])

            m = len(pool)
            if m <= 1:
                node_trees[nid] = pool
                continue

            if d == 0:
                # At root (overlap = 0), only merge small trees where delta < 0
                node_trees[nid] = pool
                continue

            # Strategy 1: Min-heap cost-delta greedy merging
            pool_pts = [x[0] for x in pool]
            pool_us = [x[1] for x in pool]
            pq = [(pool_us[idx], idx) for idx in range(m)]
            heapq.heapify(pq)
            greedy_res = []
            while len(pq) >= 2:
                u1, i1 = heapq.heappop(pq)
                u2, i2 = heapq.heappop(pq)
                p1 = pool_pts[i1]
                p2 = pool_pts[i2]
                um = merged_u(p1, u1, p2, u2)
                if um <= M and c_tree(um) < c_tree(u1) + c_tree(u2) - 1e-9:
                    new_id = len(pool_pts)
                    pool_pts.append(merge_sorted(p1, p2))
                    pool_us.append(um)
                    heapq.heappush(pq, (um, new_id))
                else:
                    greedy_res.append((p1, u1))
                    heapq.heappush(pq, (u2, i2))
            if pq:
                u_last, i_last = pq[0]
                greedy_res.append((pool_pts[i_last], u_last))

            best_res = greedy_res
            kg = len(greedy_res)
            if kg >= 2 and m <= 128:
                best_cost = sum(c_tree(u) for _, u in greedy_res)
                items_desc = sorted(pool, key=lambda x: x[1], reverse=True)
                k_cands = [kg] if kg == 2 else [kg - 1, kg]
                for k_try in k_cands:
                    bin_pts = [[] for _ in range(k_try)]
                    bin_us = [0] * k_try
                    bh = [(0, b) for b in range(k_try)]
                    ok = True
                    for pts, u in items_desc:
                        # Try lightest bins in order until one fits
                        tried = []
                        placed = False
                        while bh:
                            bu, b_idx = heapq.heappop(bh)
                            if bu == 0:
                                bin_pts[b_idx] = pts
                                bin_us[b_idx] = u
                                heapq.heappush(bh, (u, b_idx))
                                placed = True
                                break
                            um = merged_u(bin_pts[b_idx], bu, pts, u)
                            if um <= M:
                                bin_pts[b_idx] = merge_sorted(bin_pts[b_idx], pts)
                                bin_us[b_idx] = um
                                heapq.heappush(bh, (um, b_idx))
                                placed = True
                                break
                            tried.append((bu, b_idx))
                        for item in tried:
                            heapq.heappush(bh, item)
                        if not placed:
                            ok = False
                            break
                    if ok:
                        cost_b = sum(c_tree(bu) for bu in bin_us)
                        if cost_b < best_cost - 1e-9:
                            best_cost = cost_b
                            best_res = list(zip(bin_pts, bin_us))
            node_trees[nid] = best_res

        res = node_trees[0]
        return [x[0] for x in res], [x[1] for x in res]

    def global_cost_delta_merge(trees, tree_us):
        # Pass 1: Prefix-neighbor merges in sorted start-position order
        def neighbor_merge_pass(ts, us):
            cnt = len(ts)
            if cnt <= 1:
                return ts, us
            ord_t = sorted(range(cnt), key=lambda t: (ts[t][0], ts[t][-1]))
            alive = [True] * cnt
            for idx in range(cnt):
                t1 = ord_t[idx]
                if not alive[t1]:
                    continue
                checked = 0
                j = idx + 1
                while j < cnt and checked < 10:
                    t2 = ord_t[j]
                    j += 1
                    if not alive[t2]:
                        continue
                    checked += 1
                    u1 = us[t1]
                    u2 = us[t2]
                    um = merged_u(ts[t1], u1, ts[t2], u2)
                    if um <= M and c_tree(um) < c_tree(u1) + c_tree(u2) - 1e-9:
                        ts[t1] = merge_sorted(ts[t1], ts[t2])
                        us[t1] = um
                        alive[t2] = False
                        checked = 0
            return [ts[i] for i in range(cnt) if alive[i]], [us[i] for i in range(cnt) if alive[i]]

        trees, tree_us = neighbor_merge_pass(trees, tree_us)

        # Pass 2: Smallest-first global min-heap merge (catches disjoint tiny fragments)
        cnt = len(trees)
        if cnt >= 2:
            alive = [True] * cnt
            pq = [(tree_us[i], i) for i in range(cnt)]
            heapq.heapify(pq)
            out_t = []
            out_u = []
            while len(pq) >= 2:
                u1, t1 = heapq.heappop(pq)
                if not alive[t1]:
                    continue
                found_second = False
                u2 = 0
                t2 = -1
                while pq:
                    u2, t2 = heapq.heappop(pq)
                    if alive[t2]:
                        found_second = True
                        break
                if not found_second:
                    alive[t1] = False
                    out_t.append(trees[t1])
                    out_u.append(u1)
                    break
                um = merged_u(trees[t1], u1, trees[t2], u2)
                if um <= M and c_tree(um) < c_tree(u1) + c_tree(u2) - 1e-9:
                    trees[t1] = merge_sorted(trees[t1], trees[t2])
                    tree_us[t1] = um
                    alive[t2] = False
                    heapq.heappush(pq, (um, t1))
                else:
                    alive[t1] = False
                    out_t.append(trees[t1])
                    out_u.append(u1)
                    heapq.heappush(pq, (u2, t2))
            for ur, tr in pq:
                if alive[tr]:
                    alive[tr] = False
                    out_t.append(trees[tr])
                    out_u.append(ur)
            trees, tree_us = neighbor_merge_pass(out_t, out_u)
        return trees, tree_us

    def polish_tree_sizes(trees, tree_us, passes=2):
        cnt = len(trees)
        if cnt <= 1:
            return trees, tree_us
        seq_to_tree = [0] * n
        for tid, pts in enumerate(trees):
            for p in pts:
                seq_to_tree[p] = tid
        for _ in range(passes):
            changed = False
            for tid in range(cnt):
                pts = trees[tid]
                if len(pts) <= 1:
                    continue
                for p in list(pts):
                    if len(pts) <= 1:
                        break
                    idx = bisect.bisect_left(pts, p)
                    du_rem = remove_delta_u(pts, idx)
                    u_src = tree_us[tid]
                    u_src_new = u_src - du_rem
                    c_src = c_tree(u_src)
                    c_src_new = c_tree(u_src_new)
                    gain = c_src - c_src_new

                    best_dst = -1
                    best_save = 1e-9
                    best_ins_idx = 0
                    best_du_add = 0

                    cand_dsts = []
                    if p > 0:
                        cand_dsts.append(seq_to_tree[p - 1])
                    if p + 1 < n:
                        cand_dsts.append(seq_to_tree[p + 1])

                    for dst in cand_dsts:
                        if dst == tid:
                            continue
                        u_dst = tree_us[dst]
                        ins_idx, du_add = insert_delta_u(trees[dst], p)
                        u_dst_new = u_dst + du_add
                        if u_dst_new <= M:
                            save = gain - (c_tree(u_dst_new) - c_tree(u_dst))
                            if save > best_save:
                                best_save = save
                                best_dst = dst
                                best_ins_idx = ins_idx
                                best_du_add = du_add

                    if best_dst >= 0:
                        pts.pop(idx)
                        tree_us[tid] = u_src_new
                        trees[best_dst].insert(best_ins_idx, p)
                        tree_us[best_dst] += best_du_add
                        seq_to_tree[p] = best_dst
                        changed = True
            if not changed:
                break
        return trees, tree_us

    def schedule_ranks(tree_costs):
        t_cnt = len(tree_costs)
        if R <= 1:
            return [0] * t_cnt, [sum(tree_costs)], [list(range(t_cnt))]
        if t_cnt <= R:
            rank_of = list(range(t_cnt))
            loads = [0.0] * R
            rank_trees = [[] for _ in range(R)]
            for t in range(t_cnt):
                loads[t] = tree_costs[t]
                rank_trees[t].append(t)
            return rank_of, loads, rank_trees

        # LPT initialization
        rank_of = [0] * t_cnt
        loads = [0.0] * R
        rank_trees = [[] for _ in range(R)]
        rh = [(0.0, r) for r in range(R)]
        for t in sorted(range(t_cnt), key=tree_costs.__getitem__, reverse=True):
            ld, r = heapq.heappop(rh)
            rank_of[t] = r
            rank_trees[r].append(t)
            new_ld = ld + tree_costs[t]
            loads[r] = new_ld
            heapq.heappush(rh, (new_ld, r))

        # Local search: 1-move, 1-for-1 swap, 2-for-1 / 1-for-2 swap
        for _ in range(200):
            r_max = 0
            r_min = 0
            max_l = loads[0]
            min_l = loads[0]
            for r in range(1, R):
                ld = loads[r]
                if ld > max_l:
                    max_l = ld
                    r_max = r
                elif ld < min_l:
                    min_l = ld
                    r_min = r
            gap_min = max_l - min_l
            if gap_min <= 1e-9:
                break

            # 1-move from r_max to r_min
            best_t = -1
            best_pair_max = max_l
            for t in rank_trees[r_max]:
                ct = tree_costs[t]
                if min_l + ct < max_l - 1e-9:
                    pm = max_l - ct
                    if min_l + ct > pm:
                        pm = min_l + ct
                    if pm < best_pair_max - 1e-9 or (best_t == -1 and min_l + ct < max_l - 1e-9):
                        best_pair_max = pm
                        best_t = t
            if best_t != -1:
                ct = tree_costs[best_t]
                rank_trees[r_max].remove(best_t)
                rank_trees[r_min].append(best_t)
                rank_of[best_t] = r_min
                loads[r_max] -= ct
                loads[r_min] += ct
                continue

            # 1-for-1 swap between r_max and any lighter rank r
            best_swap = None
            best_swap_pm = max_l
            max_items = rank_trees[r_max]
            for r in range(R):
                if r == r_max:
                    continue
                gap = max_l - loads[r]
                if gap <= 1e-9:
                    continue
                rt = rank_trees[r]
                if len(rt) > 16:
                    sorted_rt = sorted((tree_costs[t2], t2) for t2 in rt)
                    sc_vals = [x[0] for x in sorted_rt]
                    for t1 in max_items:
                        c1 = tree_costs[t1]
                        target = c1 - 0.5 * gap
                        pos = bisect.bisect_left(sc_vals, target)
                        for off in (pos - 1, pos):
                            if 0 <= off < len(sorted_rt):
                                c2, t2 = sorted_rt[off]
                                diff = c1 - c2
                                if 1e-9 < diff < gap - 1e-9:
                                    pm = max_l - diff
                                    if loads[r] + diff > pm:
                                        pm = loads[r] + diff
                                    if pm < best_swap_pm - 1e-9 or (best_swap is None):
                                        best_swap_pm = pm
                                        best_swap = (t1, t2, r, diff)
                else:
                    for t1 in max_items:
                        c1 = tree_costs[t1]
                        for t2 in rt:
                            diff = c1 - tree_costs[t2]
                            if 1e-9 < diff < gap - 1e-9:
                                pm = max_l - diff
                                if loads[r] + diff > pm:
                                    pm = loads[r] + diff
                                if pm < best_swap_pm - 1e-9 or (best_swap is None):
                                    best_swap_pm = pm
                                    best_swap = (t1, t2, r, diff)
            if best_swap is not None:
                t1, t2, r, diff = best_swap
                rank_trees[r_max].remove(t1)
                rank_trees[r_max].append(t2)
                rank_trees[r].remove(t2)
                rank_trees[r].append(t1)
                rank_of[t1] = r
                rank_of[t2] = r_max
                loads[r_max] -= diff
                loads[r] += diff
                continue

            # 2-for-1 and 1-for-2 swaps between r_max and r_min
            swapped_21 = False
            rt_max = rank_trees[r_max]
            rt_min = rank_trees[r_min]
            if len(rt_max) >= 2 and len(rt_min) >= 1:
                sub_max = rt_max if len(rt_max) <= 16 else sorted(rt_max, key=tree_costs.__getitem__)[:16]
                sub_min = rt_min if len(rt_min) <= 16 else sorted(rt_min, key=tree_costs.__getitem__, reverse=True)[:16]
                best_21 = None
                best_21_pm = max_l
                sm_len = len(sub_max)
                for i in range(sm_len):
                    t1a = sub_max[i]
                    c1a = tree_costs[t1a]
                    for j in range(i + 1, sm_len):
                        t1b = sub_max[j]
                        c1ab = c1a + tree_costs[t1b]
                        for t2 in sub_min:
                            diff = c1ab - tree_costs[t2]
                            if 1e-9 < diff < gap_min - 1e-9:
                                pm = max_l - diff
                                if min_l + diff > pm:
                                    pm = min_l + diff
                                if pm < best_21_pm - 1e-9 or best_21 is None:
                                    best_21_pm = pm
                                    best_21 = (t1a, t1b, t2, diff)
                if best_21 is not None:
                    t1a, t1b, t2, diff = best_21
                    rt_max.remove(t1a)
                    rt_max.remove(t1b)
                    rt_max.append(t2)
                    rt_min.remove(t2)
                    rt_min.append(t1a)
                    rt_min.append(t1b)
                    rank_of[t1a] = r_min
                    rank_of[t1b] = r_min
                    rank_of[t2] = r_max
                    loads[r_max] -= diff
                    loads[r_min] += diff
                    swapped_21 = True
            if swapped_21:
                continue

            if len(rt_max) >= 1 and len(rt_min) >= 2:
                sub_max = rt_max if len(rt_max) <= 16 else sorted(rt_max, key=tree_costs.__getitem__, reverse=True)[:16]
                sub_min = rt_min if len(rt_min) <= 16 else sorted(rt_min, key=tree_costs.__getitem__)[:16]
                best_12 = None
                best_12_pm = max_l
                sn_len = len(sub_min)
                for i in range(sn_len):
                    t2a = sub_min[i]
                    c2a = tree_costs[t2a]
                    for j in range(i + 1, sn_len):
                        t2b = sub_min[j]
                        c2ab = c2a + tree_costs[t2b]
                        for t1 in sub_max:
                            diff = tree_costs[t1] - c2ab
                            if 1e-9 < diff < gap_min - 1e-9:
                                pm = max_l - diff
                                if min_l + diff > pm:
                                    pm = min_l + diff
                                if pm < best_12_pm - 1e-9 or best_12 is None:
                                    best_12_pm = pm
                                    best_12 = (t1, t2a, t2b, diff)
                if best_12 is not None:
                    t1, t2a, t2b, diff = best_12
                    rt_max.remove(t1)
                    rt_max.append(t2a)
                    rt_max.append(t2b)
                    rt_min.remove(t2a)
                    rt_min.remove(t2b)
                    rt_min.append(t1)
                    rank_of[t1] = r_min
                    rank_of[t2a] = r_max
                    rank_of[t2b] = r_max
                    loads[r_max] -= diff
                    loads[r_min] += diff
                    continue
            break

        for r in range(R):
            loads[r] = sum(tree_costs[t] for t in rank_trees[r])
        return rank_of, loads, rank_trees

    def best_two_splits(pts):
        km = len(pts)
        pref_u = [0] * km
        pref_u[0] = lens[pts[0]]
        for i in range(1, km):
            pref_u[i] = pref_u[i - 1] + lens[pts[i]] - get_lcp(pts[i - 1], pts[i])
        suff_u = [0] * km
        suff_u[km - 1] = lens[pts[km - 1]]
        for i in range(km - 2, -1, -1):
            suff_u[i] = suff_u[i + 1] + lens[pts[i]] - get_lcp(pts[i], pts[i + 1])

        best_bal = None
        best_bal_key = (float("inf"), float("inf"))
        best_sum = None
        best_sum_val = float("inf")
        for i in range(km - 1):
            u1 = pref_u[i]
            u2 = suff_u[i + 1]
            c1 = c_tree(u1)
            c2 = c_tree(u2)
            mx = c1 if c1 > c2 else c2
            sm = c1 + c2
            if (mx, sm) < best_bal_key:
                best_bal_key = (mx, sm)
                best_bal = (pts[:i + 1], u1, pts[i + 1:], u2)
            if sm < best_sum_val:
                best_sum_val = sm
                best_sum = (pts[:i + 1], u1, pts[i + 1:], u2)

        # Also try 2-way LPT split on sorted-by-len items to handle straddling elephants
        if 3 <= km <= 64:
            A = []
            B = []
            uA = 0
            uB = 0
            ok = True
            for p in sorted(pts, key=lens.__getitem__, reverse=True):
                if not A:
                    A.append(p)
                    uA = lens[p]
                elif not B:
                    B.append(p)
                    uB = lens[p]
                else:
                    idxA, duA = insert_delta_u(A, p)
                    idxB, duB = insert_delta_u(B, p)
                    nuA = uA + duA
                    nuB = uB + duB
                    fitA = nuA <= M
                    fitB = nuB <= M
                    if fitA and fitB:
                        mA = nuA if nuA > uB else uB
                        mB = uA if uA > nuB else nuB
                        if (mA, nuA + uB) <= (mB, uA + nuB):
                            A.insert(idxA, p)
                            uA = nuA
                        else:
                            B.insert(idxB, p)
                            uB = nuB
                    elif fitA:
                        A.insert(idxA, p)
                        uA = nuA
                    elif fitB:
                        B.insert(idxB, p)
                        uB = nuB
                    else:
                        ok = False
                        break
            if ok and A and B:
                cA = c_tree(uA)
                cB = c_tree(uB)
                mx = cA if cA > cB else cB
                sm = cA + cB
                if (mx, sm) < best_bal_key:
                    best_bal_key = (mx, sm)
                    best_bal = (A, uA, B, uB)
                if sm < best_sum_val:
                    best_sum = (A, uA, B, uB)

        if best_sum is not None and best_sum != best_bal:
            return [best_bal, best_sum]
        return [best_bal]

    def refine_for_makespan(trees, tree_us):
        trees = [list(pts) for pts in trees]
        tree_us = list(tree_us)
        tree_costs = [c_tree(u) for u in tree_us]
        rank_of, loads, rank_trees = schedule_ranks(tree_costs)

        best_trees = [list(pts) for pts in trees]
        best_rank_of = list(rank_of)
        best_max = max(loads)
        best_total = sum(loads)

        for _ in range(20):
            cur_max = max(loads)
            cur_min = min(loads)
            avg_l = sum(loads) / R
            if cur_max <= avg_l * 1.002 or cur_max - cur_min <= 1e-7:
                break

            heavy_ranks = [r for r in range(R) if loads[r] >= cur_max - 1e-7]
            r_max = heavy_ranks[0]
            r_min = min(range(R), key=loads.__getitem__)

            # Lightest existing tree on lightest ranks for sequence shifting
            light_ranks = sorted(range(R), key=loads.__getitem__)[:2]
            light_dst_trees = []
            for lr in light_ranks:
                if rank_trees[lr] and loads[lr] < cur_max - 1e-7:
                    lt = min(rank_trees[lr], key=tree_us.__getitem__)
                    light_dst_trees.append(lt)

            seq_to_tree = [0] * n
            for tid, pts in enumerate(trees):
                for p in pts:
                    seq_to_tree[p] = tid

            # Move Type A: Shift a sequence from r_max to a lighter rank
            best_shift = None
            best_shift_key = (cur_max, float("inf"))
            checked_seqs = 0
            for t_src in sorted(rank_trees[r_max], key=tree_costs.__getitem__, reverse=True):
                pts_src = trees[t_src]
                u_src = tree_us[t_src]
                c_src = tree_costs[t_src]
                for idx_in_t, p in enumerate(pts_src):
                    checked_seqs += 1
                    if checked_seqs > 100:
                        break
                    du_rem = remove_delta_u(pts_src, idx_in_t)
                    u_src_new = u_src - du_rem
                    c_src_new = c_tree(u_src_new) if len(pts_src) > 1 else 0.0
                    gain = c_src - c_src_new
                    new_src_rank_ld = loads[r_max] - gain

                    # Option A1: New singleton tree on r_min
                    c_new = c_tree(lens[p])
                    if loads[r_min] + c_new < cur_max - 1e-9:
                        pm = new_src_rank_ld if new_src_rank_ld > loads[r_min] + c_new else loads[r_min] + c_new
                        key = (pm, c_new - gain)
                        if key < best_shift_key:
                            best_shift_key = key
                            best_shift = (t_src, idx_in_t, p, u_src_new, -1, 0, lens[p])

                    # Option A2: Insert into compatible tree on lighter rank
                    cands = []
                    if p > 0:
                        cands.append(seq_to_tree[p - 1])
                    if p + 1 < n:
                        cands.append(seq_to_tree[p + 1])
                    for lt in light_dst_trees:
                        cands.append(lt)
                    seen_cands = set()
                    for t_dst in cands:
                        if t_dst in seen_cands or t_dst == t_src:
                            continue
                        seen_cands.add(t_dst)
                        r_dst = rank_of[t_dst]
                        if loads[r_dst] >= cur_max - 1e-9:
                            continue
                        ins_idx, du_add = insert_delta_u(trees[t_dst], p)
                        u_dst_new = tree_us[t_dst] + du_add
                        if u_dst_new <= M:
                            c_add = c_tree(u_dst_new) - tree_costs[t_dst]
                            if loads[r_dst] + c_add < cur_max - 1e-9:
                                pm = new_src_rank_ld if new_src_rank_ld > loads[r_dst] + c_add else loads[r_dst] + c_add
                                key = (pm, c_add - gain)
                                if key < best_shift_key:
                                    best_shift_key = key
                                    best_shift = (t_src, idx_in_t, p, u_src_new, t_dst, ins_idx, u_dst_new)
                if checked_seqs > 100:
                    break

            if best_shift is not None:
                t_src, idx_in_t, p, u_src_new, t_dst, ins_idx, u_dst_new = best_shift
                if t_dst == -1:
                    trees.append([p])
                    tree_us.append(u_dst_new)
                else:
                    trees[t_dst].insert(ins_idx, p)
                    tree_us[t_dst] = u_dst_new
                if len(trees[t_src]) == 1:
                    trees.pop(t_src)
                    tree_us.pop(t_src)
                else:
                    trees[t_src].pop(idx_in_t)
                    tree_us[t_src] = u_src_new

                tree_costs = [c_tree(u) for u in tree_us]
                rank_of, loads, rank_trees = schedule_ranks(tree_costs)
                new_max = max(loads)
                new_tot = sum(loads)
                if new_max < best_max - 1e-9 or (abs(new_max - best_max) <= 1e-9 and new_tot < best_total - 1e-9):
                    best_max = new_max
                    best_total = new_tot
                    best_trees = [list(pts) for pts in trees]
                    best_rank_of = list(rank_of)
                continue

            # Move Type B: Split heaviest splittable tree(s) on bottleneck ranks
            cur_heavy_cnt = len(heavy_ranks)
            cur_total = sum(loads)
            best_split_res = None
            best_split_key = (cur_max, cur_heavy_cnt, cur_total)

            splittable_rmax = [t for t in sorted(rank_trees[r_max], key=tree_costs.__getitem__, reverse=True) if len(trees[t]) >= 2]
            for t_src in splittable_rmax[:3]:
                for pts1, u1, pts2, u2 in best_two_splits(trees[t_src]):
                    cand_costs = list(tree_costs)
                    cand_costs[t_src] = c_tree(u1)
                    cand_costs.append(c_tree(u2))
                    rk2, lds2, rt2 = schedule_ranks(cand_costs)
                    mx2 = max(lds2)
                    hc2 = sum(1 for ld in lds2 if ld >= mx2 - 1e-7)
                    tot2 = sum(lds2)
                    improved = (mx2 < cur_max - 1e-9) or (abs(mx2 - cur_max) <= 1e-9 and hc2 < cur_heavy_cnt)
                    if improved and (mx2, hc2, tot2) < best_split_key:
                        best_split_key = (mx2, hc2, tot2)
                        cand_trees = [list(pts) for pts in trees]
                        cand_us = list(tree_us)
                        cand_trees[t_src] = pts1
                        cand_us[t_src] = u1
                        cand_trees.append(pts2)
                        cand_us.append(u2)
                        best_split_res = (cand_trees, cand_us, cand_costs, rk2, lds2, rt2)

            if best_split_res is None and cur_heavy_cnt >= 2:
                # Batch split 1 heaviest tree on each tied bottleneck rank
                cand_trees = [list(pts) for pts in trees]
                cand_us = list(tree_us)
                did_split = False
                for hr in heavy_ranks:
                    sp = [t for t in sorted(rank_trees[hr], key=tree_costs.__getitem__, reverse=True) if len(cand_trees[t]) >= 2]
                    if sp:
                        t_src = sp[0]
                        pts1, u1, pts2, u2 = best_two_splits(cand_trees[t_src])[0]
                        cand_trees[t_src] = pts1
                        cand_us[t_src] = u1
                        cand_trees.append(pts2)
                        cand_us.append(u2)
                        did_split = True
                if did_split:
                    cand_costs = [c_tree(u) for u in cand_us]
                    rk2, lds2, rt2 = schedule_ranks(cand_costs)
                    mx2 = max(lds2)
                    if mx2 < cur_max - 1e-9:
                        best_split_res = (cand_trees, cand_us, cand_costs, rk2, lds2, rt2)

            if best_split_res is not None:
                trees, tree_us, tree_costs, rank_of, loads, rank_trees = best_split_res
                new_max = max(loads)
                new_tot = sum(loads)
                if new_max < best_max - 1e-9 or (abs(new_max - best_max) <= 1e-9 and new_tot < best_total - 1e-9):
                    best_max = new_max
                    best_total = new_tot
                    best_trees = [list(pts) for pts in trees]
                    best_rank_of = list(rank_of)
                continue

            break

        return best_trees, best_rank_of, best_max, best_total

    # Run diverse candidate tree builders
    polish_passes = 2 if n <= 1500 else 1
    candidates = []

    t1, u1 = bottom_up_trie_pack()
    t1, u1 = global_cost_delta_merge(t1, u1)
    t1, u1 = polish_tree_sizes(t1, u1, polish_passes)
    candidates.append((t1, u1))

    # Reorder compressed trie children by subtree size ascending for DFS + Linear DP
    for nid in range(num_nodes):
        if len(children[nid]) > 1:
            children[nid].sort(key=lambda ch: lens[~ch] if ch < 0 else subtree_u[ch])
    dfs_pos = []
    stk = [0]
    while stk:
        nid = stk.pop()
        if nid < 0:
            dfs_pos.append(~nid)
        else:
            ch_list = children[nid]
            for idx in range(len(ch_list) - 1, -1, -1):
                stk.append(ch_list[idx])
    dfs_lcp = [0] * n
    for i in range(1, n):
        dfs_lcp[i] = get_lcp(dfs_pos[i - 1], dfs_pos[i])

    t2, u2 = linear_dp(dfs_pos, dfs_lcp)
    t2, u2 = global_cost_delta_merge(t2, u2)
    t2, u2 = polish_tree_sizes(t2, u2, polish_passes)
    candidates.append((t2, u2))

    if n <= 1500:
        t3, u3 = linear_dp(list(range(n)), lcp)
        t3, u3 = global_cost_delta_merge(t3, u3)
        t3, u3 = polish_tree_sizes(t3, u3, polish_passes)
        candidates.append((t3, u3))

    if R == 1:
        best_pts, _ = min(candidates, key=lambda c: sum(c_tree(u) for u in c[1]))
        return [(0, [order[p] for p in pts]) for pts in best_pts]

    # Phase 3: Multi-rank scheduling & bottleneck refinement
    scored = []
    seen_sigs = set()
    for ts, us in candidates:
        costs = [c_tree(u) for u in us]
        tot = sum(costs)
        sig = (len(ts), round(tot, 4))
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        _, loads, _ = schedule_ranks(costs)
        scored.append((max(loads), tot, ts, us))

    scored.sort(key=lambda x: (x[0], x[1]))
    top_to_refine = 2 if (n <= 1500 and len(scored) >= 2) else 1

    final_best_key = (float("inf"), float("inf"))
    final_trees = None
    final_rank_of = None
    for idx in range(top_to_refine):
        _, _, ts, us = scored[idx]
        rt, rr, rmax, rtot = refine_for_makespan(ts, us)
        if (rmax, rtot) < final_best_key:
            final_best_key = (rmax, rtot)
            final_trees = rt
            final_rank_of = rr

    return [(final_rank_of[t], [order[p] for p in pts]) for t, pts in enumerate(final_trees)]
# EVOLVE-BLOCK-END
