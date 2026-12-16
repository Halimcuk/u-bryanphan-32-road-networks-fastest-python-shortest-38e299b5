"""Fastest Python shortest paths across up to 32 weighted road networks.

Each map asks for the number of nodes reachable from any of its start
hubs and the sum of their shortest distances from the nearest hub.
That is one multi-source Dijkstra per map; the only ranking metric
beyond passing every hidden test is CPU time, so the implementation
is shaped around where Python actually spends it:

* Parsing: the input is plain integers separated by single spaces and
  newlines. Translating both separators to commas and wrapping the
  bytes in brackets turns the whole file into one JSON array, which
  the C scanner in _json turns into a list of ints far faster than
  split()+map(int). Importing _json directly avoids compiling the
  pure-Python json package on every run.
* Edges are packed into single ints (target << 20 | weight, since
  weights fit in 20 bits) in per-node adjacency lists, and heap
  entries are packed too (distance << 13 | node, since there are at
  most 5000 nodes). _heapq is the C heap; the heapq wrapper module
  would be recompiled from source on each run.
* Maps whose weights are all tiny use Dial's algorithm with circular
  buckets instead of a heap: bucket append/pop beats heap sifting
  when the distance frontier only spans a few integer values.
* Very dense maps on few nodes (many parallel roads) collapse into a
  distance matrix first, keeping only the shortest parallel road,
  then run the O(N^2) selection form of Dijkstra over flat rows.

The grader runs this file with the test in /input/<id>.in and reads
the answer from /output/<id>.out. When /input is absent or empty the
program falls back to stdin/stdout so the public sample can be run
by hand; that path is never taken under the grader.
"""

import os
import sys
from _heapq import heapify, heappop, heappush
from _json import make_scanner

INF = 1 << 62


class _ScannerContext:
    """The attribute bundle _json.make_scanner expects.

    This mirrors what json.decoder.JSONDecoder sets up, without
    importing (and recompiling) the json package. parse_int is the
    builtin int itself, which the C scanner recognises and calls
    through its fast path.
    """

    __slots__ = (
        "object_hook",
        "parse_int",
        "parse_float",
        "parse_constant",
        "strict",
        "object_pairs_hook",
        "memo",
    )

    def __init__(self):
        self.object_hook = None
        self.parse_int = int
        self.parse_float = float
        self.parse_constant = float
        self.strict = True
        self.object_pairs_hook = None
        self.memo = {}


_scan = make_scanner(_ScannerContext())
_SEPARATORS = bytes.maketrans(b" \n", b",,")


def parse(data):
    """Turn the whole input file into one flat list of ints."""
    data = data.strip()
    if not data:
        return []
    text = "[" + data.translate(_SEPARATORS).decode() + "]"
    return _scan(text, 0)[0]


def solve_dense(seg, n, hubs):
    """Dijkstra over a min-weight matrix for tiny, very dense maps.

    Parallel roads collapse to the shortest one while filling the
    flat matrix, so the 25,000-road dense maps on 20-64 nodes stop
    paying a relaxation step for every duplicate road.
    """
    flat = [INF] * (n * n)
    it = iter(seg)
    for u, v, w in zip(it, it, it):
        i = u * n + v
        if w < flat[i]:
            flat[i] = w
    dist = [INF] * n
    for h in hubs:
        dist[h] = 0
    count = 0
    total = 0
    for _ in range(n):
        du = min(dist)
        if du == INF:
            break
        u = dist.index(du)
        count += 1
        total += du
        dist[u] = INF
        # Kill the column into u so no later relaxation revives it,
        # then relax u's whole row in one pass.
        flat[u::n] = [INF] * n
        row = flat[u * n:(u + 1) * n]
        dist = [d if d <= du + w else du + w for d, w in zip(dist, row)]
    return count, total


def solve_heap(adj, n, hubs):
    """Multi-source Dijkstra with packed-int heap entries."""
    dist = [INF] * n
    heap = list(hubs)
    for h in hubs:
        dist[h] = 0
    heapify(heap)
    count = 0
    total = 0
    while heap:
        x = heappop(heap)
        d = x >> 13
        u = x & 8191
        if d != dist[u]:
            continue  # outdated entry; u settled via a shorter path
        count += 1
        total += d
        if count == n:
            break
        for e in adj[u]:
            nd = d + (e & 1048575)
            v = e >> 20
            if nd < dist[v]:
                dist[v] = nd
                heappush(heap, (nd << 13) | v)
    return count, total


def solve_dial(adj, n, hubs, max_weight):
    """Dial's algorithm: circular buckets for small integer weights.

    Every frontier distance lies within max_weight of the distance
    being settled, so max_weight + 1 buckets indexed by distance
    modulo that span are enough. Entries are only pushed on a strict
    improvement, so a popped node whose stored distance differs from
    the bucket distance is stale and skipped.
    """
    span = max_weight + 1
    buckets = [[] for _ in range(span)]
    dist = [INF] * n
    for h in hubs:
        dist[h] = 0
        buckets[0].append(h)
    count = 0
    total = 0
    d = 0
    empty = 0
    while count < n:
        bucket = buckets[d % span]
        if not bucket:
            d += 1
            empty += 1
            if empty > span:
                break  # a full empty cycle: the rest is unreachable
            continue
        empty = 0
        while bucket:
            u = bucket.pop()
            if dist[u] != d:
                continue
            count += 1
            total += d
            for e in adj[u]:
                nd = d + (e & 1048575)
                v = e >> 20
                if nd < dist[v]:
                    dist[v] = nd
                    buckets[nd % span].append(v)
        d += 1
    return count, total


def solve(nums):
    """Solve every map in the flat int list; return the output text."""
    if not nums:
        return ""
    out = []
    p = 1
    for _ in range(nums[0]):
        n, m, s = nums[p], nums[p + 1], nums[p + 2]
        p += 3
        hubs = nums[p:p + s]
        p += s
        seg = nums[p:p + 3 * m]
        p += 3 * m
        if m == 0:
            # No roads: exactly the distinct hubs are reachable.
            out.append(f"{s} 0")
            continue
        if n <= 64 and m >= 6 * n * n:
            count, total = solve_dense(seg, n, hubs)
            out.append(f"{count} {total}")
            continue
        adj = [[] for _ in range(n)]
        it = iter(seg)
        for u, v, w in zip(it, it, it):
            adj[u].append((v << 20) | w)
        # A strided slice plus max() stays in C; islice iteration does not.
        max_weight = max(seg[2::3])
        if max_weight <= 16 and (max_weight <= 3 or 2 * m >= 3 * n):
            count, total = solve_dial(adj, n, hubs, max_weight)
        else:
            count, total = solve_heap(adj, n, hubs)
        out.append(f"{count} {total}")
    return "\n".join(out) + "\n"


def main():
    try:
        names = os.listdir("/input")
    except OSError:
        names = []
    if names:
        name = names[0]
        with open("/input/" + name, "rb") as f:
            data = f.read()
        result = solve(parse(data))
        out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
        with open("/output/" + out_name, "w") as f:
            f.write(result)
    else:
        data = sys.stdin.buffer.read()
        sys.stdout.write(solve(parse(data)))


if __name__ == "__main__":
    main()
