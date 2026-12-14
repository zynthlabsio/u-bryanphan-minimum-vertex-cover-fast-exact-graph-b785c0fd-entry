import os
import sys


def mis_component(adj, cand):
    # Greedy independent set as the initial lower bound.
    def greedy(c):
        s = 0
        while c:
            bv = -1
            bd = 1 << 30
            cc = c
            while cc:
                b = cc & -cc
                v = b.bit_length() - 1
                d = (adj[v] & c).bit_count()
                if d < bd:
                    bd = d
                    bv = v
                    if d == 0:
                        break
                cc ^= b
            s += 1
            c &= ~((1 << bv) | adj[bv])
        return s

    best = greedy(cand)
    stack = [(cand, 0)]
    while stack:
        c, cur = stack.pop()
        # Reductions: degree 0 or 1 vertices join the independent set.
        # One pass applies every reduction visible in it; repeat only
        # while a pass changed something (cascade depth is small).
        while True:
            changed = False
            cc = c
            while cc:
                b = cc & -cc
                cc ^= b
                if not (c & b):
                    continue
                v = b.bit_length() - 1
                nb = adj[v] & c
                d = nb.bit_count()
                if d == 0:
                    cur += 1
                    c ^= b
                    changed = True
                elif d == 1:
                    cur += 1
                    c &= ~(b | nb)
                    changed = True
            if not changed:
                break
        if c == 0:
            if cur > best:
                best = cur
            continue
        # Cheap bound first: the candidate count alone.
        if cur + c.bit_count() <= best:
            continue
        # Bound: greedy clique cover of the remaining vertices.
        # Remember the last clique: branching inside it keeps the bound
        # tight in the exclude branch (a singleton last clique drops the
        # cover count by exactly one there).
        count = 0
        rest = c
        last_clique = 0
        while rest:
            b = rest & -rest
            v = b.bit_length() - 1
            clique = b
            cands = adj[v] & rest & ~b
            while cands:
                b2 = cands & -cands
                u = b2.bit_length() - 1
                clique |= b2
                cands &= adj[u]
            rest &= ~clique
            last_clique = clique
            count += 1
            if cur + count > best:
                break
        if cur + count <= best:
            continue
        # Branch on the max-degree vertex inside the last clique,
        # include-branch first.
        bv = -1
        bd = -1
        bnb = 0
        cc = last_clique
        while cc:
            b = cc & -cc
            v = b.bit_length() - 1
            nb = adj[v] & c
            d = nb.bit_count()
            if d > bd:
                bd = d
                bv = v
                bnb = nb
            cc ^= b
        bit = 1 << bv
        stack.append((c & ~bit, cur))
        stack.append((c & ~(bit | bnb), cur + 1))
    return best


def mis_size(adj, n):
    total = 0
    remaining = (1 << n) - 1
    while remaining:
        # One connected component, by bitmask BFS.
        lsb = remaining & -remaining
        comp = lsb
        frontier = lsb
        while frontier:
            nxt = 0
            f = frontier
            while f:
                b = f & -f
                v = b.bit_length() - 1
                nxt |= adj[v]
                f ^= b
            nxt &= remaining & ~comp
            comp |= nxt
            frontier = nxt
        remaining ^= comp
        total += mis_component(adj, comp)
    return total


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    in_name = None
    for name in os.listdir(in_dir):
        if name.endswith(".in"):
            in_name = name
            break
    if in_name is None:
        names = os.listdir(in_dir)
        in_name = names[0] if names else ""
    stem = in_name[:-3] if in_name.endswith(".in") else in_name
    with open(os.path.join(in_dir, in_name), "rb") as f:
        data = f.read()
    nums = list(map(int, data.split()))
    idx = 0
    t = nums[0]
    idx = 1
    out = []
    for _ in range(t):
        n = nums[idx]
        m = nums[idx + 1]
        idx += 2
        adj = [0] * n
        for _ in range(m):
            u = nums[idx]
            v = nums[idx + 1]
            idx += 2
            if u == v:
                continue
            if (adj[u] >> v) & 1:
                continue
            adj[u] |= 1 << v
            adj[v] |= 1 << u
        out.append(str(n - mis_size(adj, n)))
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, stem + ".out"), "w") as f:
        f.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
