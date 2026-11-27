# EVOLVE-BLOCK-START
from collections import deque
import heapq


def _lcp(a, b):
    lim = len(a) if len(a) < len(b) else len(b)
    if lim == 0 or a[0] != b[0]:
        return 0
    if lim <= 16:
        k = 1
        while k < lim and a[k] == b[k]:
            k += 1
        return k
    if a[:16] != b[:16]:
        k = 1
        while a[k] == b[k]:
            k += 1
        return k
    lo = 16
    step = 32
    while lo + step <= lim and a[lo:lo + step] == b[lo:lo + step]:
        lo += step
        step <<= 1
    hi = lim if lo + step > lim else lo + step
    while lo < hi:
        mid = (lo + hi + 1) >> 1
        if a[lo:mid] == b[lo:mid]:
            lo = mid
        else:
            hi = mid - 1
    return lo


def _tree_u(pos_list, ord_arr, seq_lens, ord_lcp, sequences):
    p0 = pos_list[0]
    u = seq_lens[ord_arr[p0]]
    for idx in range(1, len(pos_list)):
        p1 = pos_list[idx]
        if p1 == p0 + 1:
            common = ord_lcp[p1]
        elif p1 - p0 <= 16:
            common = min(ord_lcp[p0 + 1:p1 + 1])
        else:
            common = _lcp(sequences[ord_arr[p0]], sequences[ord_arr[p1]])
        u += seq_lens[ord_arr[p1]] - common
        p0 = p1
    return u


def _pair_lcp(p0, p1, ord_arr, ord_lcp, sequences):
    if p1 == p0 + 1:
        return ord_lcp[p1]
    if p1 - p0 <= 16:
        return min(ord_lcp[p0 + 1:p1 + 1])
    return _lcp(sequences[ord_arr[p0]], sequences[ord_arr[p1]])


def _monge_dp(ord_arr, ord_lcp, seq_lens, M):
    n = len(ord_arr)
    pref_len = [0] * (n + 1)
    pref_lcp = [0] * (n + 1)
    s_len = 0
    s_lcp = 0
    for i in range(n):
        s_len += seq_lens[ord_arr[i]]
        s_lcp += ord_lcp[i]
        pref_len[i + 1] = s_len
        pref_lcp[i + 1] = s_lcp

    max_valid = [0] * n
    r = 0
    for j in range(n):
        if r <= j:
            r = j + 1
        pl_j = pref_len[j]
        pc_j = pref_lcp[j + 1]
        while r < n:
            if pref_len[r + 1] - pl_j - (pref_lcp[r + 1] - pc_j) <= M:
                r += 1
            else:
                break
        max_valid[j] = r

    coef = 0.6 / M
    fixed = 0.08 * M
    dp = [0.0] * (n + 1)
    parent = [0] * (n + 1)
    dq = deque([(0, 0)])

    def cross(j1, j2):
        lo = j2 + 1
        hi = max_valid[j1] + 1
        if lo >= hi:
            return lo
        dj1 = dp[j1]
        dj2 = dp[j2]
        pl_j1 = pref_len[j1]
        pc_j1 = pref_lcp[j1 + 1]
        pl_j2 = pref_len[j2]
        pc_j2 = pref_lcp[j2 + 1]
        while lo < hi:
            mid = (lo + hi) >> 1
            pl_m = pref_len[mid]
            pc_m = pref_lcp[mid]
            u1 = pl_m - pl_j1 - (pc_m - pc_j1)
            u2 = pl_m - pl_j2 - (pc_m - pc_j2)
            if dj2 + u2 + coef * u2 * u2 <= dj1 + u1 + coef * u1 * u1:
                hi = mid
            else:
                lo = mid + 1
        return lo

    for i in range(1, n + 1):
        while dq and max_valid[dq[0][0]] < i:
            dq.popleft()
        while len(dq) >= 2 and dq[1][1] <= i:
            dq.popleft()
        j_best = dq[0][0]
        u = pref_len[i] - pref_len[j_best] - (pref_lcp[i] - pref_lcp[j_best + 1])
        dp[i] = dp[j_best] + u + coef * u * u + fixed
        parent[i] = j_best
        if i < n:
            while len(dq) >= 2 and cross(dq[-1][0], i) <= dq[-1][1]:
                dq.pop()
            t_new = cross(dq[-1][0], i) if dq else 0
            dq.append((i, t_new))

    trees = []
    cur = n
    while cur > 0:
        prev = parent[cur]
        u = pref_len[cur] - pref_len[prev] - (pref_lcp[cur] - pref_lcp[prev + 1])
        trees.append([list(range(prev, cur)), u])
        cur = prev
    trees.reverse()
    return trees


def _refine_trees(trees, ord_arr, ord_lcp, seq_lens, sequences, M):
    coef = 0.6 / M
    fixed = 0.08 * M
    k = len(trees)
    active = [True] * k

    # Pass 1: Merge pairs sharing a prefix where merging reduces total C_tree
    for i in range(k):
        if not active[i]:
            continue
        while True:
            pos_i, u_i = trees[i]
            if u_i >= M:
                break
            c_i = u_i + coef * u_i * u_i + fixed
            best_j = -1
            best_delta = -1e-9
            best_pos = None
            best_u = 0
            scanned = 0
            for j in range(i + 1, k):
                if not active[j]:
                    continue
                pos_j, u_j = trees[j]
                if pos_i[-1] < pos_j[0]:
                    common = _pair_lcp(pos_i[-1], pos_j[0], ord_arr, ord_lcp, sequences)
                    if common == 0:
                        break
                    u_m = u_i + u_j - common
                    merged_pos = None
                else:
                    if _pair_lcp(min(pos_i[-1], pos_j[0]), max(pos_i[-1], pos_j[0]), ord_arr, ord_lcp, sequences) == 0 and pos_i[0] > pos_j[-1]:
                        break
                    merged_pos = sorted(pos_i + pos_j)
                    u_m = _tree_u(merged_pos, ord_arr, seq_lens, ord_lcp, sequences)
                scanned += 1
                if u_m <= M:
                    c_j = u_j + coef * u_j * u_j + fixed
                    c_m = u_m + coef * u_m * u_m + fixed
                    delta = c_m - (c_i + c_j)
                    if delta < best_delta:
                        best_delta = delta
                        best_j = j
                        best_u = u_m
                        best_pos = merged_pos if merged_pos is not None else (pos_i + pos_j)
                if scanned >= 32:
                    break
            if best_j != -1:
                trees[i][0] = best_pos
                trees[i][1] = best_u
                active[best_j] = False
            else:
                break

    # Pass 2: Dissolve small trees (1..4 seqs) into neighboring trees if cheaper
    act_indices = [idx for idx in range(k) if active[idx]]
    for idx_pos, i in enumerate(act_indices):
        if not active[i]:
            continue
        pos_i, u_i = trees[i]
        if len(pos_i) > 4:
            continue
        c_i = u_i + coef * u_i * u_i + fixed
        lo_w = max(0, idx_pos - 12)
        hi_w = min(len(act_indices), idx_pos + 13)
        cand_js = [act_indices[w] for w in range(lo_w, hi_w) if act_indices[w] != i and active[act_indices[w]]]
        if not cand_js:
            continue
        prov = {}
        total_delta = 0.0
        ok = True
        for p in pos_i:
            best_j = -1
            best_d = 1e30
            best_state = None
            for j in cand_js:
                cur_pos, cur_u = prov[j] if j in prov else trees[j]
                if cur_u >= M:
                    continue
                new_pos = sorted(cur_pos + [p])
                new_u = _tree_u(new_pos, ord_arr, seq_lens, ord_lcp, sequences)
                if new_u <= M:
                    d_cost = (new_u + coef * new_u * new_u) - (cur_u + coef * cur_u * cur_u)
                    if d_cost < best_d:
                        best_d = d_cost
                        best_j = j
                        best_state = (new_pos, new_u)
            if best_j == -1:
                ok = False
                break
            prov[best_j] = best_state
            total_delta += best_d
            if total_delta >= c_i - 1e-9:
                ok = False
                break
        if ok:
            for j, st in prov.items():
                trees[j][0] = st[0]
                trees[j][1] = st[1]
            active[i] = False

    # Pass 3: Zero-overlap small-tree merging (only beneficial when 1.2*u1*u2/M < 0.08*M)
    small_thresh = 0.26 * M
    heap = []
    for i in range(k):
        if active[i] and trees[i][1] < small_thresh:
            heapq.heappush(heap, (trees[i][1], i))
    while len(heap) >= 2:
        u1, i1 = heapq.heappop(heap)
        if not active[i1] or trees[i1][1] != u1:
            continue
        u2, i2 = heapq.heappop(heap)
        while (not active[i2] or trees[i2][1] != u2) and heap:
            u2, i2 = heapq.heappop(heap)
        if not active[i2] or trees[i2][1] != u2:
            break
        if u1 + u2 <= M and 1.2 * u1 * u2 / M < fixed - 1e-9:
            merged_pos = sorted(trees[i1][0] + trees[i2][0])
            u_m = _tree_u(merged_pos, ord_arr, seq_lens, ord_lcp, sequences)
            if u_m <= M and (u_m + coef * u_m * u_m + fixed) < (u1 + coef * u1 * u1 + fixed + u2 + coef * u2 * u2 + fixed - 1e-9):
                trees[i1][0] = merged_pos
                trees[i1][1] = u_m
                active[i2] = False
                if u_m < small_thresh:
                    heapq.heappush(heap, (u_m, i1))
                continue
        break

    return [trees[i] for i in range(k) if active[i]]


def _build_trie_and_bfd(lex_order, lex_lcp, seq_lens, sequences, M, run_bfd):
    n = len(lex_order)
    stack = []
    for p in range(n):
        lp = seq_lens[lex_order[p]]
        if p > 0:
            h = lex_lcp[p]
            while stack and stack[-1][0] > h:
                popped = stack.pop()
                if stack and stack[-1][0] >= h:
                    stack[-1][1].append(popped)
                else:
                    stack.append([h, [popped], 0])
        if stack and stack[-1][0] == lp:
            stack[-1][1].append(p)
        else:
            stack.append([lp, [p], 0])
    while stack and stack[-1][0] > 0:
        popped = stack.pop()
        if stack and stack[-1][0] >= 0:
            stack[-1][1].append(popped)
        else:
            stack.append([0, [popped], 0])
    root = stack[0]

    s1 = [root]
    post = []
    while s1:
        node = s1.pop()
        post.append(node)
        for ch in node[1]:
            if type(ch) is list:
                s1.append(ch)

    for node in reversed(post):
        d = node[0]
        u = d
        for ch in node[1]:
            if type(ch) is int:
                u += seq_lens[lex_order[ch]] - d
            else:
                u += ch[2] - d
        node[2] = u
        node[1].sort(key=lambda ch: seq_lens[lex_order[ch]] if type(ch) is int else ch[2])

    trie_order = []
    s2 = [root]
    while s2:
        cur = s2.pop()
        if type(cur) is int:
            trie_order.append(lex_order[cur])
        else:
            s2.extend(reversed(cur[1]))

    bfd_trees = None
    if run_bfd:
        coef = 0.6 / M
        fixed = 0.08 * M
        node_trees = {}
        for node in reversed(post):
            d = node[0]
            items = []
            for ci, ch in enumerate(node[1]):
                if type(ch) is int:
                    items.append(([ch], seq_lens[lex_order[ch]], ci))
                else:
                    for seqs_c, u_c in node_trees.pop(id(ch)):
                        items.append((seqs_c, u_c, ci))
            if len(items) <= 1:
                node_trees[id(node)] = [(s, u) for s, u, _ in items]
                continue
            items.sort(key=lambda x: x[1], reverse=True)
            open_bins = []
            bin_heap = []
            done_bins = []
            for seqs_t, u_t, ci in items:
                if u_t >= M:
                    done_bins.append((seqs_t, u_t))
                    continue
                c_t = u_t + coef * u_t * u_t + fixed
                merged = False
                skipped = []
                tries = 0
                while bin_heap and tries < 3:
                    u_b, b_idx = heapq.heappop(bin_heap)
                    if u_b != open_bins[b_idx][1]:
                        continue
                    b = open_bins[b_idx]
                    if ci not in b[2]:
                        u_m = u_b + u_t - d
                        if u_m <= M and (u_m + coef * u_m * u_m + fixed) < (u_b + coef * u_b * u_b + fixed + c_t - 1e-9):
                            b[0].extend(seqs_t)
                            b[0].sort()
                            b[1] = u_m
                            b[2].add(ci)
                            heapq.heappush(bin_heap, (u_m, b_idx))
                            merged = True
                        else:
                            skipped.append((u_b, b_idx))
                        break
                    else:
                        tries += 1
                        new_seqs = sorted(b[0] + seqs_t)
                        u_m = _tree_u(new_seqs, lex_order, seq_lens, lex_lcp, sequences)
                        if u_m <= M and (u_m + coef * u_m * u_m + fixed) < (u_b + coef * u_b * u_b + fixed + c_t - 1e-9):
                            b[0] = new_seqs
                            b[1] = u_m
                            heapq.heappush(bin_heap, (u_m, b_idx))
                            merged = True
                            break
                        skipped.append((u_b, b_idx))
                for sk in skipped:
                    heapq.heappush(bin_heap, sk)
                if not merged:
                    b_idx = len(open_bins)
                    open_bins.append([list(seqs_t), u_t, {ci}])
                    heapq.heappush(bin_heap, (u_t, b_idx))
            node_trees[id(node)] = done_bins + [(b[0], b[1]) for b in open_bins]
        bfd_trees = [[s, u] for s, u in node_trees[id(root)]]

    return trie_order, bfd_trees


def _schedule_and_balance(trees, ord_arr, ord_lcp, seq_lens, sequences, M, num_ranks):
    coef = 0.6 / M
    fixed = 0.08 * M
    if num_ranks == 1:
        res = [(0, [ord_arr[p] for p in pos_list]) for pos_list, _ in trees]
        tot = sum(u + coef * u * u + fixed for _, u in trees)
        return tot, res

    items = []
    for pos_list, u in trees:
        c = u + coef * u * u + fixed
        items.append((c, u, pos_list))
    items.sort(key=lambda x: x[0], reverse=True)

    rank_trees = [[] for _ in range(num_ranks)]
    rank_loads = [0.0] * num_ranks
    pq = [(0.0, r) for r in range(num_ranks)]
    heapq.heapify(pq)
    for c, u, pos_list in items:
        ld, r = heapq.heappop(pq)
        rank_trees[r].append([pos_list, u, c])
        nl = ld + c
        rank_loads[r] = nl
        heapq.heappush(pq, (nl, r))

    def local_search(r_trees, r_loads, max_iters=250):
        for _ in range(max_iters):
            r_max = 0
            max_l = r_loads[0]
            r_min = 0
            min_l = r_loads[0]
            for r in range(1, num_ranks):
                v = r_loads[r]
                if v > max_l:
                    max_l = v
                    r_max = r
                elif v < min_l:
                    min_l = v
                    r_min = r
            if max_l - min_l <= 1e-6:
                break

            improved = False
            # 1-Move from r_max to r_min (or best light rank)
            best_move = None
            best_gain = 1e-9
            for ti, (_, _, c_t) in enumerate(r_trees[r_max]):
                if r_loads[r_min] + c_t < max_l - 1e-9:
                    # gain in sum-of-squares: max_l^2 + min_l^2 - (max_l-c)^2 - (min_l+c)^2 = 2*c*(max_l - min_l - c)
                    gain = 2.0 * c_t * (max_l - r_loads[r_min] - c_t)
                    if gain > best_gain:
                        best_gain = gain
                        best_move = (ti, r_min)
            if best_move is not None:
                ti, dst = best_move
                t = r_trees[r_max].pop(ti)
                r_trees[dst].append(t)
                r_loads[r_max] -= t[2]
                r_loads[dst] += t[2]
                continue

            # 1-1 Swap between r_max and any other rank
            best_swap = None
            best_gain = 1e-9
            for ti, (_, _, c1) in enumerate(r_trees[r_max]):
                for r in range(num_ranks):
                    if r == r_max:
                        continue
                    lr = r_loads[r]
                    if lr >= max_l - 1e-6:
                        continue
                    for tj, (_, _, c2) in enumerate(r_trees[r]):
                        diff = c1 - c2
                        if diff > 1e-9 and lr + diff < max_l - 1e-9:
                            gain = 2.0 * diff * (max_l - lr - diff)
                            if gain > best_gain:
                                best_gain = gain
                                best_swap = (ti, r, tj)
            if best_swap is not None:
                ti, r, tj = best_swap
                t1 = r_trees[r_max][ti]
                t2 = r_trees[r][tj]
                r_trees[r_max][ti] = t2
                r_trees[r][tj] = t1
                diff = t1[2] - t2[2]
                r_loads[r_max] -= diff
                r_loads[r] += diff
                improved = True
            if not improved:
                break

    local_search(rank_trees, rank_loads)
    best_t_gpu = max(rank_loads)
    best_total = sum(rank_loads)
    best_trees = [[list(t[0]) for t in rt] for rt in rank_trees]

    # Makespan-aware tree splitting on bottleneck rank when imbalanced
    min_l = min(rank_loads)
    if best_t_gpu > 0 and min_l / best_t_gpu < 0.995:
        cur_trees = [[ [list(t[0]), t[1], t[2]] for t in rt ] for rt in rank_trees]
        cur_loads = list(rank_loads)
        max_splits = min(num_ranks * 2, 16)
        for _ in range(max_splits):
            r_max = 0
            max_l = cur_loads[0]
            r_min = 0
            min_l = cur_loads[0]
            for r in range(1, num_ranks):
                v = cur_loads[r]
                if v > max_l:
                    max_l = v
                    r_max = r
                elif v < min_l:
                    min_l = v
                    r_min = r
            if min_l / max_l >= 0.995:
                break

            best_split = None
            best_score = max_l
            for ti, (t_pos, _, c_t) in enumerate(cur_trees[r_max]):
                m_len = len(t_pos)
                if m_len < 2:
                    continue
                if m_len <= 24:
                    ks = range(1, m_len)
                else:
                    step = max(1, m_len // 16)
                    ks = sorted(set(list(range(1, m_len, step)) + [m_len >> 1]))
                for k_sp in ks:
                    p_left = t_pos[:k_sp]
                    p_right = t_pos[k_sp:]
                    u_l = _tree_u(p_left, ord_arr, seq_lens, ord_lcp, sequences)
                    u_r = _tree_u(p_right, ord_arr, seq_lens, ord_lcp, sequences)
                    c_l = u_l + coef * u_l * u_l + fixed
                    c_r = u_r + coef * u_r * u_r + fixed
                    for p_keep, u_k, c_k, p_move, u_m, c_m in (
                        (p_left, u_l, c_l, p_right, u_r, c_r),
                        (p_right, u_r, c_r, p_left, u_l, c_l),
                    ):
                        nl_max = max_l - c_t + c_k
                        nl_min = min_l + c_m
                        sc = nl_max if nl_max > nl_min else nl_min
                        if sc < best_score - 1e-6:
                            best_score = sc
                            best_split = (ti, p_keep, u_k, c_k, p_move, u_m, c_m)
            if best_split is None:
                break
            ti, p_keep, u_k, c_k, p_move, u_m, c_m = best_split
            old_c = cur_trees[r_max][ti][2]
            cur_trees[r_max][ti] = [p_keep, u_k, c_k]
            cur_loads[r_max] += c_k - old_c
            cur_trees[r_min].append([p_move, u_m, c_m])
            cur_loads[r_min] += c_m
            local_search(cur_trees, cur_loads, max_iters=100)
            new_t_gpu = max(cur_loads)
            new_tot = sum(cur_loads)
            if new_t_gpu < best_t_gpu - 1e-6 or (abs(new_t_gpu - best_t_gpu) <= 1e-6 and new_tot < best_total - 1e-6):
                best_t_gpu = new_t_gpu
                best_total = new_tot
                best_trees = [[list(t[0]) for t in rt] for rt in cur_trees]
            elif new_t_gpu > best_t_gpu + 1e-6:
                break

    result = []
    for r in range(num_ranks):
        for pos_list in best_trees[r]:
            result.append((r, [ord_arr[p] for p in pos_list]))
    return best_t_gpu, result


def pack_prefix_trees(sequences, max_tokens_per_tree, num_ranks):
    n = len(sequences)
    if n == 0:
        return []
    if n == 1:
        return [(0, [0])]

    M = max_tokens_per_tree
    seq_lens = [len(s) for s in sequences]
    lex_order = sorted(range(n), key=sequences.__getitem__)
    lex_lcp = [0] * n
    for i in range(1, n):
        lex_lcp[i] = _lcp(sequences[lex_order[i - 1]], sequences[lex_order[i]])

    run_extra = n <= 2500
    trie_order, bfd_trees = _build_trie_and_bfd(
        lex_order, lex_lcp, seq_lens, sequences, M, run_bfd=run_extra
    )

    trie_lcp = [0] * n
    for i in range(1, n):
        trie_lcp[i] = _lcp(sequences[trie_order[i - 1]], sequences[trie_order[i]])

    # Candidate 1: Monge DP on size-sorted trie DFS order + refinement
    trees_trie = _monge_dp(trie_order, trie_lcp, seq_lens, M)
    trees_trie = _refine_trees(trees_trie, trie_order, trie_lcp, seq_lens, sequences, M)
    best_gpu, best_res = _schedule_and_balance(
        trees_trie, trie_order, trie_lcp, seq_lens, sequences, M, num_ranks
    )

    if run_extra:
        # Candidate 2: Monge DP on lexicographical order + refinement
        trees_lex = _monge_dp(lex_order, lex_lcp, seq_lens, M)
        trees_lex = _refine_trees(trees_lex, lex_order, lex_lcp, seq_lens, sequences, M)
        gpu2, res2 = _schedule_and_balance(
            trees_lex, lex_order, lex_lcp, seq_lens, sequences, M, num_ranks
        )
        if gpu2 < best_gpu - 1e-6:
            best_gpu, best_res = gpu2, res2

        # Candidate 3: Bottom-up Trie Cost-Delta Best-Fit Decreasing
        if bfd_trees is not None:
            gpu3, res3 = _schedule_and_balance(
                bfd_trees, lex_order, lex_lcp, seq_lens, sequences, M, num_ranks
            )
            if gpu3 < best_gpu - 1e-6:
                best_gpu, best_res = gpu3, res3

    return best_res
# EVOLVE-BLOCK-END
