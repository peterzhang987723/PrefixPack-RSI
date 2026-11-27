# EVOLVE-BLOCK-START
def pack_prefix_trees(sequences, max_tokens_per_tree, num_ranks):
    """Official AReaL _greedy_build_tries baseline (d0e216f) + round-robin rank placement."""
    trees = []
    for seq_id, seq in enumerate(sequences):
        inserted = False
        for tree in trees:
            cur = tree["root"]
            additional = 0
            for idx, tok in enumerate(seq):
                nxt = cur.get(tok)
                if nxt is None:
                    additional = len(seq) - idx
                    break
                cur = nxt
            if tree["nodes"] + additional <= max_tokens_per_tree:
                cur = tree["root"]
                for tok in seq:
                    if tok not in cur:
                        cur[tok] = {}
                    cur = cur[tok]
                tree["nodes"] += additional
                tree["seq_ids"].append(seq_id)
                inserted = True
                break
        if not inserted:
            root = {}
            cur = root
            for tok in seq:
                cur[tok] = {}
                cur = cur[tok]
            trees.append({"root": root, "nodes": len(seq), "seq_ids": [seq_id]})

    return [(idx % num_ranks, tree["seq_ids"]) for idx, tree in enumerate(trees)]
# EVOLVE-BLOCK-END
