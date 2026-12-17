"""Exact minimum vertex cover sizes for a batch of small graphs.

Reads the single batch file in /input and writes one answer per graph to
/output.  Each graph (at most 40 vertices) is split into connected
components.  A dense bipartite component is answered by Koenig's theorem
(size of a maximum matching, Hopcroft-Karp).  Every other component is
answered through a maximum independent set search over vertex bitmasks:
vertices of degree at most one are taken at once, a degree-two vertex in
a triangle is taken with its neighbours dropped, and otherwise the
search branches on a vertex of most neighbours (leave it out, or take it
and drop its neighbours), memoised on the remaining vertex mask.  Denser
components instead run a maximum-clique branch and bound on the
complement graph, pruned by a greedy colouring bound.
"""

import os
import sys
from collections import deque


def matching_size(adj, left):
    """Maximum bipartite matching size; adj[v] is a neighbour bitmask."""
    pair_u = {}
    pair_v = {}
    dist = {}

    def bfs():
        queue = deque()
        for u in left:
            if u not in pair_u:
                dist[u] = 0
                queue.append(u)
            else:
                dist[u] = -1
        found = False
        while queue:
            u = queue.popleft()
            nbrs = adj[u]
            while nbrs:
                bit = nbrs & -nbrs
                v = bit.bit_length() - 1
                nbrs ^= bit
                pu = pair_v.get(v)
                if pu is None:
                    found = True
                elif dist[pu] < 0:
                    dist[pu] = dist[u] + 1
                    queue.append(pu)
        return found

    def dfs(u):
        nbrs = adj[u]
        while nbrs:
            bit = nbrs & -nbrs
            v = bit.bit_length() - 1
            nbrs ^= bit
            pu = pair_v.get(v)
            if pu is None or (dist[pu] == dist[u] + 1 and dfs(pu)):
                pair_u[u] = v
                pair_v[v] = u
                return True
        dist[u] = -1
        return False

    size = 0
    while bfs():
        for u in left:
            if u not in pair_u and dfs(u):
                size += 1
    return size


def clique_cover_bound_mis(adj, comp):
    """Maximum independent set size via max-clique search on the complement.

    Bitset branch and bound: candidates are greedily coloured in the
    complement graph (each colour class is a clique of the original),
    and a branch dies when depth plus colour cannot beat the incumbent.
    """
    comp_adj = [0] * len(adj)
    verts = []
    rest = comp
    while rest:
        bit = rest & -rest
        v = bit.bit_length() - 1
        rest ^= bit
        verts.append(v)
        comp_adj[v] = comp & ~adj[v] & ~bit

    # Greedy incumbent: grow cliques of the complement from the
    # highest-degree starts.
    best = 0
    starts = sorted(verts, key=lambda v: -comp_adj[v].bit_count())[:3]
    for s in starts:
        cand = comp_adj[s]
        size = 1
        while cand:
            pick = -1
            pick_deg = -1
            scan = cand
            while scan:
                bit = scan & -scan
                v = bit.bit_length() - 1
                scan ^= bit
                deg = (comp_adj[v] & cand).bit_count()
                if deg > pick_deg:
                    pick_deg = deg
                    pick = v
            size += 1
            cand &= comp_adj[pick]
        if size > best:
            best = size

    def expand(cand, depth):
        nonlocal best
        order = []
        colours = []
        uncoloured = cand
        colour = 0
        while uncoloured:
            colour += 1
            avail = uncoloured
            while avail:
                bit = avail & -avail
                v = bit.bit_length() - 1
                order.append(v)
                colours.append(colour)
                uncoloured &= ~bit
                avail &= ~bit
                avail &= ~comp_adj[v]
        for i in range(len(order) - 1, -1, -1):
            if depth + colours[i] <= best:
                return
            v = order[i]
            nxt = cand & comp_adj[v]
            if nxt:
                expand(nxt, depth + 1)
            elif depth + 1 > best:
                best = depth + 1
            cand &= ~(1 << v)

    expand(comp, 0)
    return best


def component_cover(adj, comp):
    """Minimum vertex cover size of one connected component (bitmask)."""
    # Two-colour the component with bitmask frontier expansion.
    colour = [0, 0]
    seen = comp & -comp
    colour[0] = seen
    frontier = seen
    side = 0
    bipartite = True
    while frontier:
        nxt = 0
        rest = frontier
        while rest:
            bit = rest & -rest
            nxt |= adj[bit.bit_length() - 1]
            rest ^= bit
        nxt &= comp
        if nxt & colour[side]:
            bipartite = False
            break
        nxt &= ~seen
        if not nxt:
            break
        side ^= 1
        colour[side] |= nxt
        seen |= nxt
        frontier = nxt

    n = comp.bit_count()
    edges = 0
    min_deg = n
    rest = comp
    while rest:
        bit = rest & -rest
        deg = (adj[bit.bit_length() - 1] & comp).bit_count()
        edges += deg
        if deg < min_deg:
            min_deg = deg
        rest ^= bit
    edges //= 2

    if bipartite and edges >= n:
        left = []
        rest = colour[0]
        while rest:
            bit = rest & -rest
            left.append(bit.bit_length() - 1)
            rest ^= bit
        return matching_size(adj, left)

    if 2 * edges >= 5 * n or (min_deg >= 3 and 4 * edges >= 7 * n):
        return n - clique_cover_bound_mis(adj, comp)

    memo = {0: 0}

    def mis(mask):
        """Maximum independent set size inside mask."""
        got = memo.get(mask)
        if got is not None:
            return got
        # Scan degrees once: find a leaf, a triangle corner, the hub.
        hub = -1
        hub_deg = -1
        leaf = -1
        leaf_nbr = 0
        tri = -1
        tri_drop = 0
        deg_sum = 0
        rest = mask
        while rest:
            bit = rest & -rest
            v = bit.bit_length() - 1
            rest ^= bit
            nbrs = adj[v] & mask
            deg = nbrs.bit_count()
            deg_sum += deg
            if deg > hub_deg:
                hub_deg = deg
                hub = v
            if deg <= 1 and leaf < 0:
                leaf = v
                leaf_nbr = nbrs
            elif deg == 2 and tri < 0:
                a_bit = nbrs & -nbrs
                b_bit = nbrs ^ a_bit
                if adj[a_bit.bit_length() - 1] & b_bit:
                    tri = v
                    tri_drop = bit | nbrs
        if hub_deg <= 1:
            # Disjoint edges and isolated vertices.
            result = mask.bit_count() - deg_sum // 2
        elif leaf >= 0:
            # Some maximum independent set contains a leaf (or an
            # isolated vertex): take it, drop it and its neighbour.
            result = 1 + mis(mask & ~(leaf_nbr | (1 << leaf)))
        elif tri >= 0:
            # A degree-two vertex whose neighbours are adjacent can be
            # swapped into some maximum independent set.
            result = 1 + mis(mask & ~tri_drop)
        else:
            without = mis(mask & ~(1 << hub))
            with_hub = 1 + mis(mask & ~((1 << hub) | adj[hub]))
            result = without if without >= with_hub else with_hub
        memo[mask] = result
        return result

    return n - mis(comp)


def solve_batch(nums):
    answers = []
    pos = 1
    total = nums[0]
    for _ in range(total):
        n = nums[pos]
        m = nums[pos + 1]
        pos += 2
        adj = [0] * n
        for _ in range(m):
            u = nums[pos]
            v = nums[pos + 1]
            pos += 2
            adj[u] |= 1 << v
            adj[v] |= 1 << u
        rest = 0
        for v in range(n):
            if adj[v]:
                rest |= 1 << v
        cover = 0
        while rest:
            seed = rest & -rest
            comp = seed
            frontier = seed
            while frontier:
                nxt = 0
                scan = frontier
                while scan:
                    bit = scan & -scan
                    nxt |= adj[bit.bit_length() - 1]
                    scan ^= bit
                nxt &= rest & ~comp
                comp |= nxt
                frontier = nxt
            rest &= ~comp
            cover += component_cover(adj, comp)
        answers.append(str(cover))
    return answers


def main():
    if os.path.isdir("/input"):
        name = [f for f in os.listdir("/input") if f.endswith(".in")][0]
        with open(os.path.join("/input", name), "rb") as fh:
            data = fh.read()
        answers = solve_batch(list(map(int, data.split())))
        os.makedirs("/output", exist_ok=True)
        with open(os.path.join("/output", name[:-3] + ".out"), "w") as fh:
            fh.write("\n".join(answers) + "\n")
    else:
        data = sys.stdin.buffer.read()
        answers = solve_batch(list(map(int, data.split())))
        sys.stdout.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()
