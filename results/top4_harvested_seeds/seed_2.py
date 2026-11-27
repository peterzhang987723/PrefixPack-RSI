# EVOLVE-BLOCK-START
import heapq


def pack_prefix_trees(sequences, max_tokens_per_tree, num_ranks):
    """Prefix-trie cost-aware packing with exact LCP RMQ, DP candidate, and split-balanced rank scheduling."""
    n = len(sequences)
    if n == 0:
        return []

    M = max_tokens_per_tree
    R = num_ranks

    def cost(u):
        return u + 0.6 * (u * u / M) + 0.08 * M

    def lcp_len(a, b):
        lim = len(a) if len(a) < len(b) else len(b)
        k = 0
        while k + 64 <= lim and a[k : k + 64] == b[k : k + 64]:
            k += 64
        while k + 8 <= lim and a[k : k + 8] == b[k : k + 8]:
            k += 8
        while k < lim and a[k] == b[k]:
            k += 1
        return k

    # Sort sequence indices lexicographically
    order = sorted(range(n), key=sequences.__getitem__)

    # Deduplicate identical sequences into unique leaves
    leaf_seqs = [[order[0]]]
    first_seq = sequences[order[0]]
    leaf_len = [len(first_seq)]
    lcp_prev = [0]
    prev_seq = first_seq
    prev_len = len(first_seq)

    for pos in range(1, n):
        sid = order[pos]
        seq = sequences[sid]
        cur_len = len(seq)
        lcp = lcp_len(prev_seq, seq)
        if lcp == prev_len == cur_len:
            leaf_seqs[-1].append(sid)
        else:
            leaf_seqs.append([sid])
            leaf_len.append(cur_len)
            lcp_prev.append(lcp)
            prev_seq = seq
            prev_len = cur_len

    m = len(leaf_len)
    if m == 1:
        return [(0, list(leaf_seqs[0]))]

    # Build O(1) Sparse Table RMQ over lcp_prev[0..m-1]
    lg = [0] * (m + 1)
    for i in range(2, m + 1):
        lg[i] = lg[i >> 1] + 1
    st = [lcp_prev[:]]
    k = 1
    while (1 << k) <= m:
        prev_row = st[k - 1]
        half = 1 << (k - 1)
        limit = m - (1 << k) + 1
        st.append([
            a if a < b else b
            for a, b in zip(prev_row[:limit], prev_row[half : half + limit])
        ])
        k += 1

    def lcp_between(a, b):
        l = a + 1
        j = lg[b - l + 1]
        row = st[j]
        x = row[l]
        y = row[b - (1 << j) + 1]
        return x if x < y else y

    def exact_u(leaves):
        u = leaf_len[leaves[0]]
        prev = leaves[0]
        for idx in range(1, len(leaves)):
            cur = leaves[idx]
            u += leaf_len[cur] - lcp_between(prev, cur)
            prev = cur
        return u

    # Build compressed prefix trie iteratively: node = [depth, leaf_indices, children]
    root = [0, [], []]
    stack = [root]
    for i in range(m):
        d = lcp_prev[i]
        while stack[-1][0] > d:
            top = stack.pop()
            if stack[-1][0] < d:
                stack.append([d, [], [top]])
                break
            stack[-1][2].append(top)
        L = leaf_len[i]
        if L == d:
            stack[-1][1].append(i)
        else:
            stack.append([L, [i], []])
    while len(stack) > 1:
        top = stack.pop()
        stack[-1][2].append(top)

    # Iterative post-order traversal list
    post_order = []
    dfs = [root]
    while dfs:
        node = dfs.pop()
        post_order.append(node)
        for ch in node[2]:
            dfs.append(ch)
    rev_post = post_order[::-1]

    def run_trie_pack(balance_bins):
        node_res = {}
        for node in rev_post:
            d, term_leaves, children = node
            nid = id(node)
            if not children:
                lf = term_leaves[0]
                node_res[nid] = [(leaf_len[lf], [lf])]
                continue

            items = []
            for cid, ch in enumerate(children):
                ch_trees = node_res.pop(id(ch))
                for u, leaves in ch_trees:
                    items.append((u, leaves, cid))

            if term_leaves:
                # Zero marginal cost to attach strict-prefix leaves to any child tree
                u0, l0, cid0 = items[0]
                items[0] = (u0, sorted(term_leaves + l0), cid0)

            if len(items) == 1:
                u0, l0, _ = items[0]
                node_res[nid] = [(u0, l0)]
                continue

            items.sort(key=lambda x: x[0], reverse=True)

            # Best-Fit Decreasing with exact C_tree cost-delta check
            bins = []  # [u_bin, leaves_bin, cid_set]
            for u_it, l_it, cid in items:
                c_it = cost(u_it)
                best_idx = -1
                best_u_new = -1
                best_merged_l = None
                for bi, b in enumerate(bins):
                    u_bin, l_bin, cids = b
                    if cid not in cids:
                        u_new = u_bin + u_it - d
                        if u_new > M:
                            continue
                        merged_l = None
                    else:
                        merged_l = sorted(l_bin + l_it)
                        u_new = exact_u(merged_l)
                        if u_new > M:
                            continue
                    if cost(u_new) <= cost(u_bin) + c_it + 1e-12:
                        if u_new > best_u_new:
                            best_u_new = u_new
                            best_idx = bi
                            best_merged_l = merged_l
                if best_idx >= 0:
                    b = bins[best_idx]
                    b[0] = best_u_new
                    if best_merged_l is not None:
                        b[1] = best_merged_l
                    else:
                        b[1].extend(l_it)
                    b[2].add(cid)
                else:
                    bins.append([u_it, list(l_it), {cid}])

            if balance_bins and len(bins) >= 2 and len(items) > len(bins):
                # Keep minimum bin count B = len(bins), try balancing U across B bins
                num_b = len(bins)
                bal_bins = [[0, [], set()] for _ in range(num_b)]
                ok = True
                for u_it, l_it, cid in items:
                    c_it = cost(u_it)
                    best_bi = -1
                    best_u_cur = M + 1
                    best_u_new = -1
                    best_ml = None
                    for bi, b in enumerate(bal_bins):
                        u_bin, l_bin, cids = b
                        if u_bin == 0:
                            if 0 < best_u_cur:
                                best_u_cur = 0
                                best_bi = bi
                                best_u_new = u_it
                                best_ml = None
                            continue
                        if cid not in cids:
                            u_new = u_bin + u_it - d
                            if u_new > M:
                                continue
                            ml = None
                        else:
                            ml = sorted(l_bin + l_it)
                            u_new = exact_u(ml)
                            if u_new > M:
                                continue
                        if cost(u_new) <= cost(u_bin) + c_it + 1e-12:
                            if u_bin < best_u_cur:
                                best_u_cur = u_bin
                                best_bi = bi
                                best_u_new = u_new
                                best_ml = ml
                    if best_bi < 0:
                        ok = False
                        break
                    b = bal_bins[best_bi]
                    b[0] = best_u_new
                    if best_ml is not None:
                        b[1] = best_ml
                    else:
                        b[1].extend(l_it)
                    b[2].add(cid)
                if ok:
                    old_c = sum(cost(b[0]) for b in bins)
                    new_c = sum(cost(b[0]) for b in bal_bins)
                    if new_c <= old_c + 1e-9:
                        bins = bal_bins

            node_res[nid] = [(b[0], sorted(b[1])) for b in bins]

        return node_res[id(root)]

    def run_contiguous_dp():
        dp = [float("inf")] * (m + 1)
        dp[0] = 0.0
        prev_idx = [0] * (m + 1)
        prev_u = [0] * (m + 1)
        max_span = 128 if m > 600 else m
        for i in range(m):
            base = dp[i]
            u = leaf_len[i]
            j = i
            lim_j = i + max_span
            if lim_j > m:
                lim_j = m
            while True:
                c = base + cost(u)
                if c < dp[j + 1]:
                    dp[j + 1] = c
                    prev_idx[j + 1] = i
                    prev_u[j + 1] = u
                j += 1
                if j >= lim_j:
                    break
                u += leaf_len[j] - lcp_prev[j]
                if u > M:
                    break
        raw_trees = []
        cur = m
        while cur > 0:
            p = prev_idx[cur]
            raw_trees.append((prev_u[cur], list(range(p, cur))))
            cur = p
        # Merge small unrelated trees at root (d=0) if cost-beneficial
        raw_trees.sort(key=lambda x: x[0], reverse=True)
        bins = []
        for u_it, l_it in raw_trees:
            c_it = cost(u_it)
            best_idx = -1
            best_u_new = -1
            for bi, b in enumerate(bins):
                u_new = b[0] + u_it
                if u_new <= M and cost(u_new) <= cost(b[0]) + c_it + 1e-12:
                    if u_new > best_u_new:
                        best_u_new = u_new
                        best_idx = bi
            if best_idx >= 0:
                bins[best_idx][0] = best_u_new
                bins[best_idx][1].extend(l_it)
            else:
                bins.append([u_it, l_it])
        return [(b[0], sorted(b[1])) for b in bins]

    def pack_to_ranks(tree_costs):
        if R == 1:
            return [sum(tree_costs)], [list(range(len(tree_costs)))]

        loads = [0.0] * R
        assign = [[] for _ in range(R)]
        t_order = sorted(range(len(tree_costs)), key=tree_costs.__getitem__, reverse=True)
        if R <= 16:
            for tid in t_order:
                r_best = 0
                l_best = loads[0]
                for r in range(1, R):
                    if loads[r] < l_best:
                        l_best = loads[r]
                        r_best = r
                assign[r_best].append(tid)
                loads[r_best] += tree_costs[tid]
        else:
            rh = [(0.0, r) for r in range(R)]
            heapq.heapify(rh)
            for tid in t_order:
                ld, r = heapq.heappop(rh)
                assign[r].append(tid)
                ld += tree_costs[tid]
                loads[r] = ld
                heapq.heappush(rh, (ld, r))

        # Local search: 1-move, 1-swap, and fallback 2-for-1 swap
        for _ in range(120):
            r_max = 0
            l_max = loads[0]
            l_min = loads[0]
            for r in range(1, R):
                lr = loads[r]
                if lr > l_max:
                    l_max = lr
                    r_max = r
                elif lr < l_min:
                    l_min = lr
            if l_max - l_min <= 1e-9:
                break

            best_type = 0  # 1: move, 2: swap11, 3: swap12, 4: swap21
            best_pair_max = l_max - 1e-9
            best_sq_gain = 0.0
            best_info = None

            max_list = assign[r_max]
            # 1-move from r_max
            for idx1, tid1 in enumerate(max_list):
                c1 = tree_costs[tid1]
                new_a = l_max - c1
                if new_a >= l_max - 1e-9:
                    continue
                for r in range(R):
                    if r == r_max:
                        continue
                    lr = loads[r]
                    new_b = lr + c1
                    if new_b < l_max - 1e-9:
                        pmax = new_a if new_a > new_b else new_b
                        gain = c1 * (l_max - lr - c1)
                        if pmax < best_pair_max - 1e-12 or (
                            abs(pmax - best_pair_max) <= 1e-12 and gain > best_sq_gain + 1e-12
                        ):
                            best_pair_max = pmax
                            best_sq_gain = gain
                            best_type = 1
                            best_info = (idx1, r)

            # 1-swap with r_max
            for idx1, tid1 in enumerate(max_list):
                c1 = tree_costs[tid1]
                for r in range(R):
                    if r == r_max:
                        continue
                    lr = loads[r]
                    r_list = assign[r]
                    for idx2, tid2 in enumerate(r_list):
                        c2 = tree_costs[tid2]
                        delta = c1 - c2
                        if delta <= 1e-9:
                            continue
                        new_a = l_max - delta
                        new_b = lr + delta
                        if new_b < l_max - 1e-9:
                            pmax = new_a if new_a > new_b else new_b
                            gain = delta * (l_max - lr - delta)
                            if pmax < best_pair_max - 1e-12 or (
                                abs(pmax - best_pair_max) <= 1e-12 and gain > best_sq_gain + 1e-12
                            ):
                                best_pair_max = pmax
                                best_sq_gain = gain
                                best_type = 2
                                best_info = (idx1, r, idx2)

            # Fallback 2-for-1 / 1-for-2 swaps when stuck
            if best_type == 0 and len(max_list) <= 12:
                k_max = len(max_list)
                for r in range(R):
                    if r == r_max:
                        continue
                    r_list = assign[r]
                    k_r = len(r_list)
                    if k_r > 12:
                        continue
                    lr = loads[r]
                    # 1 on r_max vs 2 on r
                    if k_r >= 2:
                        for idx1, tid1 in enumerate(max_list):
                            c1 = tree_costs[tid1]
                            for i2a in range(k_r):
                                c2a = tree_costs[r_list[i2a]]
                                for i2b in range(i2a + 1, k_r):
                                    delta = c1 - (c2a + tree_costs[r_list[i2b]])
                                    if delta <= 1e-9:
                                        continue
                                    new_a = l_max - delta
                                    new_b = lr + delta
                                    if new_b < l_max - 1e-9:
                                        pmax = new_a if new_a > new_b else new_b
                                        gain = delta * (l_max - lr - delta)
                                        if pmax < best_pair_max - 1e-12 or (
                                            abs(pmax - best_pair_max) <= 1e-12 and gain > best_sq_gain + 1e-12
                                        ):
                                            best_pair_max = pmax
                                            best_sq_gain = gain
                                            best_type = 3
                                            best_info = (idx1, r, i2a, i2b)
                    # 2 on r_max vs 1 on r
                    if k_max >= 2:
                        for i1a in range(k_max):
                            c1a = tree_costs[max_list[i1a]]
                            for i1b in range(i1a + 1, k_max):
                                c1 = c1a + tree_costs[max_list[i1b]]
                                for idx2, tid2 in enumerate(r_list):
                                    delta = c1 - tree_costs[tid2]
                                    if delta <= 1e-9:
                                        continue
                                    new_a = l_max - delta
                                    new_b = lr + delta
                                    if new_b < l_max - 1e-9:
                                        pmax = new_a if new_a > new_b else new_b
                                        gain = delta * (l_max - lr - delta)
                                        if pmax < best_pair_max - 1e-12 or (
                                            abs(pmax - best_pair_max) <= 1e-12 and gain > best_sq_gain + 1e-12
                                        ):
                                            best_pair_max = pmax
                                            best_sq_gain = gain
                                            best_type = 4
                                            best_info = (i1a, i1b, r, idx2)

            if best_type == 0:
                break

            if best_type == 1:
                idx1, r = best_info
                tid1 = max_list.pop(idx1)
                assign[r].append(tid1)
                c1 = tree_costs[tid1]
                loads[r_max] -= c1
                loads[r] += c1
            elif best_type == 2:
                idx1, r, idx2 = best_info
                tid1 = max_list[idx1]
                tid2 = assign[r][idx2]
                max_list[idx1] = tid2
                assign[r][idx2] = tid1
                delta = tree_costs[tid1] - tree_costs[tid2]
                loads[r_max] -= delta
                loads[r] += delta
            elif best_type == 3:
                idx1, r, i2a, i2b = best_info
                tid1 = max_list.pop(idx1)
                r_list = assign[r]
                tid2b = r_list.pop(i2b)
                tid2a = r_list.pop(i2a)
                max_list.append(tid2a)
                max_list.append(tid2b)
                r_list.append(tid1)
                delta = tree_costs[tid1] - tree_costs[tid2a] - tree_costs[tid2b]
                loads[r_max] -= delta
                loads[r] += delta
            else:
                i1a, i1b, r, idx2 = best_info
                tid1b = max_list.pop(i1b)
                tid1a = max_list.pop(i1a)
                r_list = assign[r]
                tid2 = r_list.pop(idx2)
                max_list.append(tid2)
                r_list.append(tid1a)
                r_list.append(tid1b)
                delta = tree_costs[tid1a] + tree_costs[tid1b] - tree_costs[tid2]
                loads[r_max] -= delta
                loads[r] += delta

        return loads, assign

    def optimize_with_splits(init_trees):
        cur_trees = [(exact_u(l), l) for _, l in init_trees]
        cur_costs = [cost(u) for u, _ in cur_trees]
        loads, assign = pack_to_ranks(cur_costs)

        best_t_gpu = max(loads)
        best_trees = [l for _, l in cur_trees]
        best_assign = [list(a) for a in assign]

        if R == 1:
            return best_t_gpu, best_trees, best_assign

        max_splits = min(2 * R, 16)
        no_improve = 0
        for _ in range(max_splits):
            l_max = max(loads)
            l_min = min(loads)
            if l_max - l_min <= 1e-6:
                break

            r_max = 0
            for r in range(R):
                if loads[r] >= l_max - 1e-9:
                    r_max = r
                    break

            best_split = None
            best_score = (l_max + 1e9, 1e18)

            for tid in assign[r_max]:
                _, leaves = cur_trees[tid]
                kl = len(leaves)
                if kl < 2:
                    continue
                c_old = cur_costs[tid]
                rem_max = l_max - c_old

                # Find two lightest ranks after removing tid from r_max
                v1 = 1e30
                v2 = 1e30
                other_max = 0.0
                for r in range(R):
                    val = rem_max if r == r_max else loads[r]
                    if r != r_max and val > other_max:
                        other_max = val
                    if val < v1:
                        v2 = v1
                        v1 = val
                    elif val < v2:
                        v2 = val

                pref_u = [0] * kl
                pref_u[0] = leaf_len[leaves[0]]
                for j in range(1, kl):
                    pref_u[j] = pref_u[j - 1] + leaf_len[leaves[j]] - lcp_between(leaves[j - 1], leaves[j])

                suff_u = [0] * kl
                suff_u[kl - 1] = leaf_len[leaves[kl - 1]]
                for j in range(kl - 2, -1, -1):
                    suff_u[j] = suff_u[j + 1] + leaf_len[leaves[j]] - lcp_between(leaves[j], leaves[j + 1])

                for j in range(1, kl):
                    ua = pref_u[j - 1]
                    ub = suff_u[j]
                    ca = cost(ua)
                    cb = cost(ub)
                    hi_c = ca if ca > cb else cb
                    lo_c = cb if ca > cb else ca
                    nr1 = v1 + hi_c
                    nr2 = v2 + lo_c
                    if nr1 >= l_max - 1e-9 or nr2 >= l_max - 1e-9:
                        continue
                    nmax = other_max
                    if nr1 > nmax:
                        nmax = nr1
                    if nr2 > nmax:
                        nmax = nr2
                    if rem_max > nmax:
                        nmax = rem_max
                    extra = ca + cb - c_old
                    sc = (round(nmax, 9), extra)
                    if sc < best_score:
                        best_score = sc
                        best_split = (tid, j, ua, ub, ca, cb)

            if best_split is None:
                break

            tid, j, ua, ub, ca, cb = best_split
            _, leaves = cur_trees[tid]
            cur_trees[tid] = (ua, leaves[:j])
            cur_costs[tid] = ca
            cur_trees.append((ub, leaves[j:]))
            cur_costs.append(cb)

            loads, assign = pack_to_ranks(cur_costs)
            cur_t_gpu = max(loads)
            if cur_t_gpu < best_t_gpu - 1e-9:
                best_t_gpu = cur_t_gpu
                best_trees = [l for _, l in cur_trees]
                best_assign = [list(a) for a in assign]
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= R:
                    break

        return best_t_gpu, best_trees, best_assign

    candidates = [
        run_trie_pack(False),
        run_trie_pack(True),
        run_contiguous_dp(),
    ]

    seen = set()
    global_best_t = float("inf")
    global_best_trees = None
    global_best_assign = None

    for cand in candidates:
        sig = tuple(sorted(tuple(l) for _, l in cand))
        if sig in seen:
            continue
        seen.add(sig)
        t_gpu, trees_l, assign_r = optimize_with_splits(cand)
        if t_gpu < global_best_t:
            global_best_t = t_gpu
            global_best_trees = trees_l
            global_best_assign = assign_r

    result = []
    for r in range(R):
        for tid in global_best_assign[r]:
            seq_indices = []
            for lf in global_best_trees[tid]:
                seq_indices.extend(leaf_seqs[lf])
            result.append((r, seq_indices))
    return result
# EVOLVE-BLOCK-END
