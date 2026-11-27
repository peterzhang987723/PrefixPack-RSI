# EVOLVE-BLOCK-START
from collections import deque


def pack_prefix_trees(sequences, max_tokens_per_tree, num_ranks):
    n = len(sequences)
    if n == 0:
        return []
    if n == 1:
        return [(0, [0])]
    if num_ranks < 1:
        num_ranks = 1

    m = max_tokens_per_tree
    c2 = 0.6 / m
    c0 = 0.08 * m

    def tree_cost(u):
        return u + c2 * u * u + c0

    # 1. Global lexicographical sort (C-speed list comparison)
    order = sorted(range(n), key=sequences.__getitem__)

    # 2. Fast exponential-probing + binary-search LCP on adjacent sorted sequences
    lcp = [0] * n
    for i in range(1, n):
        a = sequences[order[i - 1]]
        b = sequences[order[i]]
        la = len(a)
        lb = len(b)
        ml = la if la < lb else lb
        if ml == 0 or a[0] != b[0]:
            lcp[i] = 0
        else:
            lo = 1
            step = 16
            while lo + step <= ml and a[lo:lo + step] == b[lo:lo + step]:
                lo += step
                step <<= 1
            hi = lo + step - 1 if lo + step <= ml else ml
            while lo < hi:
                mid = (lo + hi + 1) >> 1
                if a[lo:mid] == b[lo:mid]:
                    lo = mid
                else:
                    hi = mid - 1
            lcp[i] = lo

    # 3. Build compressed prefix trie in O(N) and reorder siblings to group packable subtrees
    lens_lex = [len(sequences[idx]) for idx in order]
    node_depth = [0]
    node_children = [[-1]]  # leaves stored as ~pos (< 0)
    stack = [0]
    for i in range(1, n):
        d = lcp[i]
        last_popped = None
        while node_depth[stack[-1]] > d:
            last_popped = stack.pop()
        top = stack[-1]
        if node_depth[top] < d:
            u = len(node_depth)
            node_depth.append(d)
            moved = node_children[top][-1] if last_popped is None else last_popped
            node_children[top][-1] = u
            node_children.append([moved])
            stack.append(u)
            top = u
        node_children[top].append(~i)

    # Topological post-order of internal nodes
    post_order = []
    dfs_s = [0]
    while dfs_s:
        u = dfs_s.pop()
        post_order.append(u)
        for c in node_children[u]:
            if c >= 0:
                dfs_s.append(c)
    post_order.reverse()

    num_nodes = len(node_depth)
    node_extra = [0] * num_nodes
    depth_thresh = 0.134 * m

    for u in post_order:
        d = node_depth[u]
        ch = node_children[u]
        total_w = 0
        zeros = []
        small = []
        large = []
        cap = m - d
        for c in ch:
            if c < 0:
                w = lens_lex[~c] - d
            else:
                w = (node_depth[c] - d) + node_extra[c]
            total_w += w
            if w == 0:
                zeros.append(c)
            elif w <= cap:
                small.append((w, c))
            else:
                large.append((w, c))
        node_extra[u] = total_w

        if len(ch) >= 2:
            if d > depth_thresh and len(small) >= 2:
                if len(small) <= 64:
                    small.sort(key=lambda x: x[0], reverse=True)
                    bins = []
                    bin_loads = []
                    for w, c in small:
                        best_b = -1
                        best_rem = cap + 1
                        for bi in range(len(bins)):
                            rem = cap - bin_loads[bi]
                            if w <= rem < best_rem:
                                best_rem = rem
                                best_b = bi
                                if rem == w:
                                    break
                        if best_b >= 0:
                            bins[best_b].append(c)
                            bin_loads[best_b] += w
                        else:
                            bins.append([c])
                            bin_loads.append(w)
                    bin_order = sorted(range(len(bins)), key=bin_loads.__getitem__)
                    reordered_small = []
                    for bi in bin_order:
                        reordered_small.extend(bins[bi])
                else:
                    small.sort(key=lambda x: x[0])
                    lo_p, hi_p = 0, len(small) - 1
                    reordered_small = []
                    while lo_p <= hi_p:
                        cur_w, cur_c = small[hi_p]
                        hi_p -= 1
                        reordered_small.append(cur_c)
                        while lo_p <= hi_p and cur_w + small[lo_p][0] <= cap:
                            cur_w += small[lo_p][0]
                            reordered_small.append(small[lo_p][1])
                            lo_p += 1
                large.sort(key=lambda x: x[0])
                node_children[u] = zeros + [c for _, c in large] + reordered_small
            else:
                small.sort(key=lambda x: x[0])
                large.sort(key=lambda x: x[0])
                node_children[u] = zeros + [c for _, c in small] + [c for _, c in large]

    # Flatten reordered trie in DFS order with exact O(N) adjacent LCPs
    dfs_order = []
    dfs_lcp = []
    dfs_stack = [(0, 0)]
    while dfs_stack:
        u, inc_lcp = dfs_stack.pop()
        if u < 0:
            dfs_order.append(order[~u])
            dfs_lcp.append(inc_lcp)
        else:
            ch = node_children[u]
            d = node_depth[u]
            for j in range(len(ch) - 1, 0, -1):
                dfs_stack.append((ch[j], d))
            dfs_stack.append((ch[0], inc_lcp))

    # 4. Exact O(N) Convex Hull Trick 1D DP for contiguous prefix partitioning
    def dp_partition(seq_ord, adj_lcp):
        l_arr = [len(sequences[idx]) for idx in seq_ord]
        pref = [0] * n
        for i in range(1, n):
            pref[i] = pref[i - 1] + l_arr[i] - adj_lcp[i]
        start = [l_arr[i] - pref[i] for i in range(n)]
        max_p = [m - start[i] for i in range(n)]

        dp = [0.0] * (n + 1)
        parent = [0] * (n + 1)
        a_coef = [0.0] * n
        b_coef = [0.0] * n
        dq = deque()

        for r in range(n):
            p = pref[r]
            while dq and p > max_p[dq[0]]:
                dq.popleft()
            sr = start[r]
            ar = dp[r] + sr + c2 * sr * sr
            br = 2.0 * c2 * sr
            a_coef[r] = ar
            b_coef[r] = br

            while dq:
                b = dq[-1]
                bb = b_coef[b]
                if bb == br:
                    if ar <= a_coef[b]:
                        dq.pop()
                    else:
                        break
                elif len(dq) >= 2:
                    a = dq[-2]
                    ba = b_coef[a]
                    p_bc = (ar - a_coef[b]) / (bb - br)
                    if ba == bb:
                        kill_ab = max_p[a] + 1.0
                    else:
                        p_ab = (a_coef[b] - a_coef[a]) / (ba - bb)
                        kill_ab = p_ab if p_ab < max_p[a] + 1.0 else max_p[a] + 1.0
                    if p_bc <= kill_ab:
                        dq.pop()
                    else:
                        break
                else:
                    break
            dq.append(r)

            while len(dq) >= 2 and (a_coef[dq[1]] + b_coef[dq[1]] * p) <= (a_coef[dq[0]] + b_coef[dq[0]] * p):
                dq.popleft()

            best_l = dq[0]
            parent[r + 1] = best_l
            dp[r + 1] = a_coef[best_l] + b_coef[best_l] * p + p + c2 * p * p + c0

        intervals = []
        cur = n
        while cur > 0:
            l = parent[cur]
            u_val = l_arr[l] + pref[cur - 1] - pref[l]
            intervals.append((l, cur - 1, u_val))
            cur = l
        intervals.reverse()
        return dp[n], intervals, l_arr

    dp_lex, int_lex, l_lex = dp_partition(order, lcp)
    dp_dfs, int_dfs, l_dfs = dp_partition(dfs_order, dfs_lcp)

    if dp_dfs <= dp_lex:
        seq_order, adj_lcp, intervals, l_arr = dfs_order, dfs_lcp, int_dfs, l_dfs
    else:
        seq_order, adj_lcp, intervals, l_arr = order, lcp, int_lex, l_lex

    # 5. Block-RMQ on adj_lcp for fast non-contiguous U(A U B) computation
    block_mins = [min(adj_lcp[i:i + 16]) for i in range(0, n, 16)]

    def rmq(l, r):
        if r - l < 32:
            return min(adj_lcp[l:r + 1])
        bl = l >> 4
        br = r >> 4
        res = min(adj_lcp[l:(bl + 1) << 4])
        if bl + 1 < br:
            mid_m = min(block_mins[bl + 1:br])
            if mid_m < res:
                res = mid_m
        right_m = min(adj_lcp[br << 4:r + 1])
        return right_m if right_m < res else res

    def calc_tree_u(g_ids):
        u_val = l_arr[g_ids[0]]
        prev = g_ids[0]
        for idx in g_ids[1:]:
            u_val += l_arr[idx] - rmq(prev + 1, idx)
            prev = idx
        return u_val

    def merge_two_gids(g1, u1, g2, u2):
        if g1[-1] < g2[0]:
            return g1 + g2, u1 + u2 - rmq(g1[-1] + 1, g2[0])
        if g2[-1] < g1[0]:
            return g2 + g1, u1 + u2 - rmq(g2[-1] + 1, g1[0])
        merged = []
        i, j = 0, 0
        lg1, lg2 = len(g1), len(g2)
        while i < lg1 and j < lg2:
            if g1[i] < g2[j]:
                merged.append(g1[i])
                i += 1
            else:
                merged.append(g2[j])
                j += 1
        if i < lg1:
            merged.extend(g1[i:])
        elif j < lg2:
            merged.extend(g2[j:])
        return merged, calc_tree_u(merged)

    # Represent active trees
    t_gids = [list(range(l, r + 1)) for l, r, _ in intervals]
    t_u = [u_val for _, _, u_val in intervals]
    t_cost = [tree_cost(u_val) for u_val in t_u]
    alive = [True] * len(t_gids)

    # 6a. Post-DP shared-prefix tree merging within same root token
    buckets = {}
    for tid, gids in enumerate(t_gids):
        tok0 = sequences[seq_order[gids[0]]][0]
        if tok0 not in buckets:
            buckets[tok0] = [tid]
        else:
            buckets[tok0].append(tid)

    for b_list in buckets.values():
        if len(b_list) < 2:
            continue
        changed = True
        while changed and len(b_list) >= 2:
            changed = False
            b_list.sort(key=lambda tid: t_gids[tid][0])
            new_b = []
            used = set()
            lb = len(b_list)
            for idx_i in range(lb):
                ti = b_list[idx_i]
                if ti in used:
                    continue
                best_j = -1
                best_gain = 1e-9
                best_merged = None
                best_um = 0
                limit = lb if idx_i + 16 > lb else idx_i + 16
                for idx_j in range(idx_i + 1, limit):
                    tj = b_list[idx_j]
                    if tj in used:
                        continue
                    mg, um = merge_two_gids(t_gids[ti], t_u[ti], t_gids[tj], t_u[tj])
                    if um <= m:
                        gain = t_cost[ti] + t_cost[tj] - tree_cost(um)
                        if gain > best_gain:
                            best_gain = gain
                            best_j = tj
                            best_merged = mg
                            best_um = um
                if best_j >= 0:
                    used.add(best_j)
                    t_gids[ti] = best_merged
                    t_u[ti] = best_um
                    t_cost[ti] = tree_cost(best_um)
                    alive[best_j] = False
                    changed = True
                new_b.append(ti)
            b_list = new_b

    # 6b. Cross-prefix small-tree merging (saving 0.08*M launch overhead)
    small_tids = sorted(
        [tid for tid, ok in enumerate(alive) if ok and t_u[tid] < 0.37 * m],
        key=t_u.__getitem__,
    )
    active_count = sum(1 for ok in alive if ok)
    if active_count > num_ranks and len(small_tids) >= 2:
        # Iteratively pair smallest compatible trees while total count > num_ranks
        p_idx = 0
        while active_count > num_ranks and p_idx + 1 < len(small_tids):
            t1 = small_tids[p_idx]
            if not alive[t1]:
                p_idx += 1
                continue
            t2 = small_tids[p_idx + 1]
            if not alive[t2]:
                p_idx += 1
                continue
            if t_u[t1] + t_u[t2] <= m:
                mg, um = merge_two_gids(t_gids[t1], t_u[t1], t_gids[t2], t_u[t2])
                if um <= m and tree_cost(um) < t_cost[t1] + t_cost[t2] - 1e-9:
                    t_gids[t1] = mg
                    t_u[t1] = um
                    t_cost[t1] = tree_cost(um)
                    alive[t2] = False
                    active_count -= 1
                    p_idx += 2
                    continue
            p_idx += 1

    # Compact surviving trees
    trees_gids = []
    trees_u = []
    trees_cost = []
    for tid, ok in enumerate(alive):
        if ok:
            trees_gids.append(t_gids[tid])
            trees_u.append(t_u[tid])
            trees_cost.append(t_cost[tid])

    if num_ranks == 1:
        return [(0, [seq_order[g] for g in gids]) for gids in trees_gids]

    # 7. LPT initial assignment across num_ranks
    rank_trees = [[] for _ in range(num_ranks)]
    loads = [0.0] * num_ranks
    sorted_tids = sorted(range(len(trees_gids)), key=trees_cost.__getitem__, reverse=True)
    for tid in sorted_tids:
        min_r = 0
        min_l = loads[0]
        for r in range(1, num_ranks):
            if loads[r] < min_l:
                min_l = loads[r]
                min_r = r
        rank_trees[min_r].append(tid)
        loads[min_r] += trees_cost[tid]

    # 8. Makespan-minimizing local search: Move, Swap, and Prefix-Aware Split+Move
    flat_moves = 0
    splits_done = 0
    max_splits = min(64, 4 * num_ranks)

    for _ in range(300):
        max_r = 0
        min_r = 0
        cur_max = loads[0]
        cur_min = loads[0]
        for r in range(1, num_ranks):
            lr = loads[r]
            if lr > cur_max:
                cur_max = lr
                max_r = r
            elif lr < cur_min:
                cur_min = lr
                min_r = r
        if cur_max - cur_min <= 1e-9:
            break

        best_type = 0  # 1=move, 2=swap
        best_new_max = cur_max
        best_sq_delta = -1e-9
        best_arg = None

        # 8a. 1-tree move from max_r to min_r
        for t in rank_trees[max_r]:
            ct = trees_cost[t]
            nl_max = cur_max - ct
            nl_min = cur_min + ct
            nm = nl_max if nl_max > nl_min else nl_min
            sq_d = (nl_max * nl_max + nl_min * nl_min) - (cur_max * cur_max + cur_min * cur_min)
            if nm < best_new_max - 1e-9 or (nm <= best_new_max + 1e-12 and sq_d < best_sq_delta):
                best_new_max = nm
                best_sq_delta = sq_d
                best_type = 1
                best_arg = t

        # 8b. 1-for-1 swap between max_r and lightest ranks
        max_list = rank_trees[max_r]
        if len(max_list) > 32:
            max_cand = sorted(max_list, key=trees_cost.__getitem__, reverse=True)[:16] + \
                       sorted(max_list, key=trees_cost.__getitem__)[:16]
        else:
            max_cand = max_list

        other_ranks = sorted([r for r in range(num_ranks) if loads[r] < cur_max - 1e-9], key=loads.__getitem__)[:4]
        for r2 in other_ranks:
            lr2 = loads[r2]
            r2_list = rank_trees[r2]
            if len(r2_list) > 32:
                r2_cand = sorted(r2_list, key=trees_cost.__getitem__)[:32]
            else:
                r2_cand = r2_list
            for t1 in max_cand:
                c1 = trees_cost[t1]
                for t2 in r2_cand:
                    c2_t = trees_cost[t2]
                    if c1 <= c2_t:
                        continue
                    nl1 = cur_max - c1 + c2_t
                    nl2 = lr2 - c2_t + c1
                    nm = nl1 if nl1 > nl2 else nl2
                    sq_d = (nl1 * nl1 + nl2 * nl2) - (cur_max * cur_max + lr2 * lr2)
                    if nm < best_new_max - 1e-9 or (nm <= best_new_max + 1e-12 and sq_d < best_sq_delta):
                        best_new_max = nm
                        best_sq_delta = sq_d
                        best_type = 2
                        best_arg = (t1, r2, t2)

        if best_type != 0 and (best_new_max < cur_max - 1e-9 or flat_moves < 25):
            if best_new_max >= cur_max - 1e-9:
                flat_moves += 1
            else:
                flat_moves = 0
            if best_type == 1:
                t = best_arg
                rank_trees[max_r].remove(t)
                rank_trees[min_r].append(t)
                ct = trees_cost[t]
                loads[max_r] -= ct
                loads[min_r] += ct
            else:
                t1, r2, t2 = best_arg
                rank_trees[max_r].remove(t1)
                rank_trees[r2].remove(t2)
                rank_trees[max_r].append(t2)
                rank_trees[r2].append(t1)
                diff = trees_cost[t1] - trees_cost[t2]
                loads[max_r] -= diff
                loads[r2] += diff
            continue

        # 8c. Split a multi-sequence tree on max_r and move/absorb part onto min_r
        if splits_done >= max_splits:
            break
        mean_load = sum(loads) / num_ranks
        if cur_max <= mean_load * 1.001:
            break

        best_split = None
        best_split_max = cur_max - 1e-9
        best_split_cost_inc = 1e18

        # Identify smallest tree on min_r for potential absorption
        min_absorb_tid = -1
        if rank_trees[min_r]:
            min_absorb_tid = min(rank_trees[min_r], key=trees_u.__getitem__)

        splittable = [t for t in rank_trees[max_r] if len(trees_gids[t]) >= 2]
        if len(splittable) > 16:
            splittable = sorted(splittable, key=trees_cost.__getitem__, reverse=True)[:16]

        for t in splittable:
            gids = trees_gids[t]
            lg = len(gids)
            pref_u = [0] * lg
            suff_u = [0] * lg
            pref_u[0] = l_arr[gids[0]]
            for idx in range(1, lg):
                pref_u[idx] = pref_u[idx - 1] + l_arr[gids[idx]] - rmq(gids[idx - 1] + 1, gids[idx])
            suff_u[lg - 1] = l_arr[gids[lg - 1]]
            for idx in range(lg - 2, -1, -1):
                suff_u[idx] = l_arr[gids[idx]] - rmq(gids[idx] + 1, gids[idx + 1]) + suff_u[idx + 1]

            ct = trees_cost[t]
            for k in range(1, lg):
                ul = pref_u[k - 1]
                ur = suff_u[k]
                cl = tree_cost(ul)
                cr = tree_cost(ur)
                c_inc = cl + cr - ct

                # Option 1: keep left on max_r, move right to min_r
                nl1 = cur_max - ct + cl
                nl2 = cur_min + cr
                nm = nl1 if nl1 > nl2 else nl2
                if nm < best_split_max or (abs(nm - best_split_max) <= 1e-9 and c_inc < best_split_cost_inc):
                    best_split_max = nm
                    best_split_cost_inc = c_inc
                    best_split = (t, k, True, -1, ul, ur, cl, cr, None, 0)

                # Option 2: keep right on max_r, move left to min_r
                nl1 = cur_max - ct + cr
                nl2 = cur_min + cl
                nm = nl1 if nl1 > nl2 else nl2
                if nm < best_split_max or (abs(nm - best_split_max) <= 1e-9 and c_inc < best_split_cost_inc):
                    best_split_max = nm
                    best_split_cost_inc = c_inc
                    best_split = (t, k, False, -1, ul, ur, cl, cr, None, 0)

                # Option 3: absorb moved side into min_absorb_tid on min_r if feasible
                if min_absorb_tid >= 0:
                    ua = trees_u[min_absorb_tid]
                    ca = trees_cost[min_absorb_tid]
                    if ur + ua <= m:
                        mg, um = merge_two_gids(trees_gids[min_absorb_tid], ua, gids[k:], ur)
                        cm = tree_cost(um)
                        nl1 = cur_max - ct + cl
                        nl2 = cur_min - ca + cm
                        nm = nl1 if nl1 > nl2 else nl2
                        c_inc_a = cl + cm - ct - ca
                        if nm < best_split_max or (abs(nm - best_split_max) <= 1e-9 and c_inc_a < best_split_cost_inc):
                            best_split_max = nm
                            best_split_cost_inc = c_inc_a
                            best_split = (t, k, True, min_absorb_tid, ul, ur, cl, cr, mg, um)
                    if ul + ua <= m:
                        mg, um = merge_two_gids(trees_gids[min_absorb_tid], ua, gids[:k], ul)
                        cm = tree_cost(um)
                        nl1 = cur_max - ct + cr
                        nl2 = cur_min - ca + cm
                        nm = nl1 if nl1 > nl2 else nl2
                        c_inc_a = cr + cm - ct - ca
                        if nm < best_split_max or (abs(nm - best_split_max) <= 1e-9 and c_inc_a < best_split_cost_inc):
                            best_split_max = nm
                            best_split_cost_inc = c_inc_a
                            best_split = (t, k, False, min_absorb_tid, ul, ur, cl, cr, mg, um)

        if best_split is None:
            break

        t, k, keep_left, abs_tid, ul, ur, cl, cr, mg, um = best_split
        gids = trees_gids[t]
        old_ct = trees_cost[t]
        if keep_left:
            stay_gids, stay_u, stay_c = gids[:k], ul, cl
            move_gids, move_u, move_c = gids[k:], ur, cr
        else:
            stay_gids, stay_u, stay_c = gids[k:], ur, cr
            move_gids, move_u, move_c = gids[:k], ul, cl

        trees_gids[t] = stay_gids
        trees_u[t] = stay_u
        trees_cost[t] = stay_c
        loads[max_r] += stay_c - old_ct

        if abs_tid >= 0:
            old_ca = trees_cost[abs_tid]
            cm = tree_cost(um)
            trees_gids[abs_tid] = mg
            trees_u[abs_tid] = um
            trees_cost[abs_tid] = cm
            loads[min_r] += cm - old_ca
        else:
            new_tid = len(trees_gids)
            trees_gids.append(move_gids)
            trees_u.append(move_u)
            trees_cost.append(move_c)
            rank_trees[min_r].append(new_tid)
            loads[min_r] += move_c

        splits_done += 1
        flat_moves = 0

    result = []
    for r in range(num_ranks):
        for tid in rank_trees[r]:
            result.append((r, [seq_order[g] for g in trees_gids[tid]]))
    return result
# EVOLVE-BLOCK-END
