"""The mapping code of notebook 15, copied without changes.

Source: https://github.com/rishav-singh15/snn-mapping-study
        notebooks/15_mapping_benchmark.ipynb, commit 3ed5eec, cells 2 to 6.

This file is the reference, not part of the app. Two things use it:
  - scripts/make_stacked_savings.py, which recalculates the 73 % saving
  - tests/test_same_as_notebook.py, which checks that the hopwise package gives the same mappings

Do not edit it. Only this header and the import lines are new.
"""
import json, math, os, time

import numpy as np
from numba import njit

NETS = os.environ.get('HOPWISE_NETWORKS', '')          # folder with chb01.npz, chb02.npz, ... from notebook 14

# CELL 2: the cost model and the fast search routines
E_R, E_T, L_R, L_T = 1.7, 3.5, 2.1, 5.3
CAP = 32

class Net:
    '''One mapping problem. Edge e: source neuron src[e] (-1 = arrives from outside the chip), weight w[e], targets pins[ptr[e]:ptr[e+1]].'''
    def __init__(self, n, edges, sizes, rate, greedy_edges=None):
        edges = [(s, np.asarray(d, np.int64), float(w)) for s, d, w in edges if w > 0 and len(d)]
        self.n, self.sizes, self.rate = n, list(sizes), np.asarray(rate, float); self.k = math.ceil(n / CAP); self.g = 2 ** max(1, math.ceil(math.log2(math.sqrt(self.k))))
        self.src = np.array([s for s, _, _ in edges], np.int64); self.w = np.array([w for _, _, w in edges])
        self.ptr = np.cumsum([0] + [len(d) for _, d, _ in edges]).astype(np.int64); self.pins = np.concatenate([d for _, d, _ in edges])
        inc = [[] for _ in range(n)]
        for e, (_, d, _) in enumerate(edges):
            for v in d: inc[v].append(e)
        self.iptr = np.cumsum([0] + [len(a) for a in inc]).astype(np.int64); self.inc = np.array(sum(inc, []), np.int64)
        self.out = np.full(n, -1, np.int64)
        for e, s in enumerate(self.src):
            if s >= 0: self.out[s] = e
        self.greedy_edges = greedy_edges if greedy_edges is not None else edges      # what the greedy method sees
        self.edges = edges

@njit(cache=False)
def _hm(part, x, y, src, w, ptr, pins, k):
    H = 0.0; M = 0.0; seen = np.full(k, -1, np.int64)
    for e in range(len(w)):
        a = part[src[e]] if src[e] >= 0 else -1
        ax, ay = (x[a], y[a]) if a >= 0 else (0, 0)                  # outside input enters at the corner (0, 0)
        for q in range(ptr[e], ptr[e + 1]):
            c = part[pins[q]]
            if c != a and seen[c] != e: seen[c] = e; M += w[e]; H += w[e] * (abs(ax - x[c]) + abs(ay - y[c]))
    return H, M

def score(net, part, pos):
    '''energy (pJ per step), average latency (ns), ELP, messages per step'''
    H, M = _hm(part, pos[:, 0], pos[:, 1], net.src, net.w, net.ptr, net.pins, len(pos))
    en = H * (E_R + E_T) + M * E_R; lat = (H * (L_R + L_T) + M * L_R) / M if M else 0.0
    return en, lat, en * lat, M

@njit(cache=False)
def _traffic(part, src, w, ptr, pins, k):
    S = np.zeros((k + 1, k + 1)); seen = np.full(k, -1, np.int64)     # row k = the input port
    for e in range(len(w)):
        a = part[src[e]] if src[e] >= 0 else k
        for q in range(ptr[e], ptr[e + 1]):
            c = part[pins[q]]
            if c != a and seen[c] != e: seen[c] = e; S[a, c] += w[e]; S[c, a] += w[e]
    return S
def traffic(net, part): return _traffic(part, net.src, net.w, net.ptr, net.pins, int(part.max()) + 1)

@njit(cache=False)
def _hops(S, pos):
    k = len(pos); h = 0.0
    for i in range(k):
        h += S[k, i] * (pos[i, 0] + pos[i, 1])
        for j in range(i): h += S[i, j] * (abs(pos[i, 0] - pos[j, 0]) + abs(pos[i, 1] - pos[j, 1]))
    return h

@njit(cache=False)
def _change(S, pos, k, i, nx, ny, j):
    ox, oy = pos[i, 0], pos[i, 1]; d = S[k, i] * (nx + ny - ox - oy)
    for q in range(k):
        if q != i and q != j: d += S[i, q] * (abs(nx - pos[q, 0]) + abs(ny - pos[q, 1]) - abs(ox - pos[q, 0]) - abs(oy - pos[q, 1]))
    if j >= 0:
        d += S[k, j] * (ox + oy - nx - ny)
        for q in range(k):
            if q != i and q != j: d += S[j, q] * (abs(ox - pos[q, 0]) + abs(oy - pos[q, 1]) - abs(nx - pos[q, 0]) - abs(ny - pos[q, 1]))
    return d

@njit(cache=False)
def _anneal(S, start, g, steps, seed, heat, swaps_only):
    '''simulated annealing of core positions. heat = 0 gives a plain "accept if better" search'''
    np.random.seed(seed); pos = start.copy(); k = len(pos); at = np.full((g, g), -1, np.int64)
    for i in range(k): at[pos[i, 0], pos[i, 1]] = i
    t0 = 0.0; cnt = 0; probe = min(100, steps // 10)
    for _ in range(probe):
        i = np.random.randint(k); nx = np.random.randint(g); ny = np.random.randint(g)
        if nx == pos[i, 0] and ny == pos[i, 1]: continue
        d = _change(S, pos, k, i, nx, ny, at[nx, ny])
        if d > 0: t0 += d; cnt += 1
    t0 = heat * (t0 / cnt if cnt else 1.0); steps -= probe
    h = 0.0; bh = 0.0; best = pos.copy()
    for s in range(steps):
        i = np.random.randint(k)
        if swaps_only: j = np.random.randint(k); nx, ny = pos[j, 0], pos[j, 1]
        else: nx = np.random.randint(g); ny = np.random.randint(g)
        ox, oy = pos[i, 0], pos[i, 1]
        if nx == ox and ny == oy: continue
        j = at[nx, ny]; d = _change(S, pos, k, i, nx, ny, j); T = t0 * 0.001 ** (s / steps)
        if d < 0 or (T > 0 and np.random.random() < math.exp(-d / T)):
            pos[i, 0] = nx; pos[i, 1] = ny; at[nx, ny] = i; at[ox, oy] = j
            if j >= 0: pos[j, 0] = ox; pos[j, 1] = oy
            h += d
            if h < bh - 1e-12: bh = h; best[:] = pos
    return best

def hilbert(k, g):
    out = []
    for d in range(k):
        t = d; x = y = 0; s = 1
        while s < g:
            rx = 1 & (t // 2); ry = 1 & (t ^ rx)
            if ry == 0:
                if rx == 1: x = s - 1 - x; y = s - 1 - y
                x, y = y, x
            x += s * rx; y += s * ry; t //= 4; s *= 2
        out.append((x, y))
    return np.array(out, np.int64)

@njit(cache=False)
def _neurons(part, dist, src, w, ptr, pins, iptr, inc, out, k, cap, steps, t0, t1, seed):
    '''Move or swap neurons between cores. dist[a][b] = cost of one message from core a to core b, row k = input port.'''
    np.random.seed(seed); n = len(part); part = part.copy(); size = np.zeros(k, np.int64); cnt = np.zeros((len(w), k), np.int32)
    for v in range(n): size[part[v]] += 1
    for e in range(len(w)):
        for q in range(ptr[e], ptr[e + 1]): cnt[e, part[pins[q]]] += 1
    def move(v, b):
        a = part[v]; d = 0.0
        for q in range(iptr[v], iptr[v + 1]):
            e = inc[q]; s = part[src[e]] if src[e] >= 0 else k
            cnt[e, a] -= 1; cnt[e, b] += 1
            if cnt[e, a] == 0 and a != s: d -= w[e] * dist[s, a]
            if cnt[e, b] == 1 and b != s: d += w[e] * dist[s, b]
        e = out[v]
        if e >= 0:
            z = 0.0
            for c in range(k):
                if cnt[e, c] > 0:
                    if c != a: z -= dist[a, c]
                    if c != b: z += dist[b, c]
            d += z * w[e]
        part[v] = b
        return d
    h = 0.0; bh = 0.0; best = part.copy()
    for s in range(steps):
        v = np.random.randint(n); a = part[v]
        if np.random.random() < 0.85:                                  # usually go where a connected neuron lives
            if out[v] >= 0 and (iptr[v] == iptr[v + 1] or np.random.random() < 0.5):
                e = out[v]; b = part[pins[np.random.randint(ptr[e], ptr[e + 1])]]
            elif iptr[v] < iptr[v + 1]:
                e = inc[np.random.randint(iptr[v], iptr[v + 1])]
                if src[e] >= 0 and np.random.random() < 0.3: b = part[src[e]]
                else: b = part[pins[np.random.randint(ptr[e], ptr[e + 1])]]
            else: b = np.random.randint(k)
        else: b = np.random.randint(k)
        if b == a: continue
        u = -1
        if size[b] >= cap:
            while True:
                u = np.random.randint(n)
                if part[u] == b: break
        d = move(v, b)
        if u >= 0: d += move(u, a)
        T = t0 * (t1 / t0) ** (s / steps) if t0 > 0 else 0.0
        if d < 0 or (T > 0 and np.random.random() < math.exp(-d / T)):
            h += d
            if u < 0: size[a] -= 1; size[b] += 1
            if h < bh - 1e-12: bh = h; best[:] = part
        else:
            if u >= 0: move(u, b)
            move(v, a)
    return best

def dist_matrix(pos, hop_aware=True):
    p = np.vstack([pos, [[0, 0]]]); d = np.abs(p[:, None] - p[None]).sum(-1).astype(float)
    D = d * (E_R + E_T) + E_R if hop_aware else np.ones_like(d)
    return D
def move_neurons(net, part, D, steps, t0, t1, seed):
    return _neurons(part, D, net.src, net.w, net.ptr, net.pins, net.iptr, net.inc, net.out, len(D) - 1, CAP, steps, t0, t1, seed)

# CELL 3: partitioning methods
SIZES = [64, 128, 128, 64, 32, 1]; SCALE = 10000
from collections import Counter

# ---------- partitioning ----------
def p_layer(net, seed):
    full, rest, start = [], [], 0
    for n in net.sizes:
        ids = list(range(start, start + n)); start += n; q = n // CAP
        full += [ids[i * CAP:(i + 1) * CAP] for i in range(q)]
        if ids[q * CAP:]: rest.append(ids[q * CAP:])
    shared = []
    for b in sorted(rest, key=len, reverse=True):
        for c in shared:
            if len(c) + len(b) <= CAP: c += b; break
        else: shared.append(list(b))
    part = np.zeros(net.n, np.int64)
    for p, c in enumerate(sorted(full + shared, key=min)): part[c] = p
    return part

def p_greedy(net, seed):
    '''greedy overlap, as in the earlier notebooks'''
    inb = {v: set() for v in range(net.n)}
    for e, (_, d, _) in enumerate(net.greedy_edges):
        for v in d: inb[int(v)].add(e)
    left = set(range(net.n)); part = np.zeros(net.n, np.int64); p = 0
    while left:
        v = max(left, key=lambda i: net.rate[i]); left.remove(v); core = [v]; seen = set(inb[v])
        while len(core) < CAP and left:
            v = max(left, key=lambda i: len(inb[i] & seen)); left.remove(v); core.append(v); seen |= inb[v]
        part[core] = p; p += 1
    return part

def renumber(part):
    first = {}
    for c in part: first.setdefault(int(c), len(first))
    return np.array([first[int(c)] for c in part], np.int64)

def fit_cores(net, part, pos):
    """Mt-KaHyPar's layout mode rarely puts one neuron too many on the corner core. Move it to the core where it costs least."""
    while np.bincount(part).max() > CAP:
        size = np.bincount(part); full = int(size.argmax()); best = None
        for v in np.where(part == full)[0]:
            for c in np.where(size < CAP)[0]:
                t = part.copy(); t[v] = c; e = score(net, t, pos)[0]
                if best is None or e < best[0]: best = (e, t)
        part = best[1]
    return part

_K = None
def _kahypar(net, seed, mode):
    '''mode: graph, hyper (fewest messages) or layout (Mt-KaHyPar's own layout-aware mapping)'''
    global _K
    import mtkahypar as mt
    if _K is None: _K = mt.initialize(1)
    mt.set_seed(seed); W = lambda w: max(1, int(round(w * SCALE)))
    ctx = _K.context_from_preset(mt.PresetType.DETERMINISTIC_QUALITY if mode != 'layout' else mt.PresetType.QUALITY); ctx.logging = False
    if mode == 'graph':
        e = [(int(s), int(d), W(w)) for s, ds, w in net.edges if s >= 0 for d in ds]
        ctx.set_partitioning_parameters(net.k, 0.0, mt.Objective.CUT); ctx.set_individual_target_block_weights([CAP] * net.k)
        g = _K.create_graph(ctx, net.n, len(e), [(a, b) for a, b, _ in e], [1] * net.n, [c for _, _, c in e]); r = g.partition(ctx)
        return renumber([r.block_id(i) for i in range(net.n)])
    port = net.n if (mode == 'layout' and (net.src < 0).any()) else None; n = net.n + (port is not None)
    e = [([int(s)] if s >= 0 else [port] if port is not None else []) + [int(v) for v in d] for s, d, _ in net.edges]; w = [W(x) for _, _, x in net.edges]
    keep = [i for i, a in enumerate(e) if len(a) > 1]; e = [e[i] for i in keep]; w = [w[i] for i in keep]
    if mode == 'hyper':
        ctx.set_partitioning_parameters(net.k, 0.0, mt.Objective.KM1); ctx.set_individual_target_block_weights([CAP] * net.k)
        r = _K.create_hypergraph(ctx, n, len(e), e, [1] * n, w).partition(ctx)
        return renumber([r.block_id(i) for i in range(net.n)])
    g = net.g; cell = lambda x, y: x * g + y; ge = [(cell(x, y), cell(x + 1, y)) for x in range(g - 1) for y in range(g)] + [(cell(x, y), cell(x, y + 1)) for x in range(g) for y in range(g - 1)]
    ctx.set_mapping_parameters(g * g, 0.03); ctx.set_individual_target_block_weights([CAP + (port is not None and i == 0) for i in range(g * g)])
    h = _K.create_hypergraph(ctx, n, len(e), e, [1] * n, w)
    if port is not None: h.add_fixed_vertices([-1] * net.n + [0], g * g)
    r = h.map_onto_graph(_K.create_target_graph(ctx, g * g, len(ge), ge, [1] * len(ge)), ctx); b = np.array([r.block_id(i) for i in range(net.n)])
    used = np.unique(b); part = np.searchsorted(used, b).astype(np.int64); pos = np.array([(c // g, c % g) for c in used], np.int64)
    return fit_cores(net, part, pos), pos
def safe_layout(net, seed, limit=60):
    """Mt-KaHyPar's layout mode crashes on some networks and would take the whole run down. So each call gets its own process.
    Returns (partition, positions), or None after a crash or a timeout."""
    import os, pickle, select, signal
    r, w = os.pipe(); pid = os.fork()
    if pid == 0:
        try:
            os.close(r)
            with os.fdopen(w, 'wb') as f: pickle.dump(_kahypar(net, seed, 'layout'), f)
        finally: os._exit(0)
    os.close(w); data = b''; end = time.time() + limit
    while True:
        ready, _, _ = select.select([r], [], [], max(0, end - time.time()))
        if not ready: os.kill(pid, signal.SIGKILL); data = b''; break
        part = os.read(r, 1 << 20)
        if not part: break
        data += part
    os.close(r); os.waitpid(pid, 0)
    try: return pickle.loads(data)
    except Exception: return None
def p_kgraph(net, seed): return _kahypar(net, seed, 'graph')
def p_khyper(net, seed): return _kahypar(net, seed, 'hyper')

def messages(net, part): return score(net, part, np.zeros((int(part.max()) + 1, 2), np.int64))[3]

def p_edgemap(net, seed):
    '''streaming partition of EdgeMap: neurons one by one, each to the core with the best gain = spikes kept inside - alpha * growth of size^2.
    The paper does not give alpha for our weights, so five values are tried and the best result is kept.'''
    A = np.zeros((net.n, net.n))
    for s, d, w in net.edges:
        if s >= 0: A[s, d] += w; A[d, s] += w
    best = None
    for alpha in np.array([0.0, 0.01, 0.1, 1.0, 10.0]) * A[A > 0].mean():
        part = np.full(net.n, -1); size = np.zeros(net.k); inside = np.zeros((net.n, net.k))
        for v in range(net.n):
            gain = inside[v] - alpha * (2 * size + 1); gain[size >= CAP] = -np.inf
            c = int(np.argmax(gain)); part[v] = c; size[c] += 1; inside[:, c] += A[v]
        part = renumber(part); m = messages(net, part)
        if best is None or m < best[0]: best = (m, part)
    return best[1]

FLAT = lambda k: np.ones((k + 1, k + 1))
def p_greedy_repair(net, seed):
    '''greedy overlap, then move neurons while the number of messages drops'''
    p = p_greedy(net, seed); return renumber(move_neurons(net, p, FLAT(net.k), 800000, 0.0, 0.0, seed))

# CELL 4: placement methods
# ---------- placement ----------
BUDGET = 40000
def l_anneal(net, part, seed): return _anneal(traffic(net, part), hilbert(int(part.max()) + 1, net.g), net.g, BUDGET, seed, 1.0, False)
def l_swaps(net, part, seed): return _anneal(traffic(net, part), hilbert(int(part.max()) + 1, net.g), net.g, BUDGET, seed, 0.0, True)

def l_spectral(net, part, seed):
    '''spectral placement of the hypergraph mapping paper: Laplacian of cores that share hyperedges, then snap to free cells'''
    k = int(part.max()) + 1; B = np.zeros((len(net.w), k + 1))
    for e, (s, d, w) in enumerate(net.edges): B[e, part[d]] = 1; B[e, part[s] if s >= 0 else k] = 1
    B = B[:, :k]; Wm = (B * net.w[:, None]).T @ B; deg = np.maximum(np.diag(Wm).copy(), 1e-12); L = -Wm / np.sqrt(np.outer(deg, deg)); np.fill_diagonal(L, 1.0)
    val, vec = np.linalg.eigh(L); xy = vec[:, 1:3] if k > 2 else np.c_[np.arange(k), np.zeros(k)]
    xy = (xy - xy.min(0)) / np.maximum(np.ptp(xy, axis=0), 1e-12); a = math.ceil(math.sqrt(k)); b = math.ceil(k / a); S = traffic(net, part); best = None
    for wx, wy in {(a, b), (b, a)}:
        cells = [(i, j) for i in range(wx) for j in range(wy)]
        for fx in (0, 1):                                              # mirror images are equal inside the chip but not towards the input port
            for fy in (0, 1):
                free = list(cells); pos = np.zeros((k, 2), np.int64); q = np.c_[abs(fx - xy[:, 0]) * (wx - 1), abs(fy - xy[:, 1]) * (wy - 1)]
                for p in np.argsort(-deg): c = min(free, key=lambda c: (c[0] - q[p, 0]) ** 2 + (c[1] - q[p, 1]) ** 2); free.remove(c); pos[p] = c
                h = _hops(S, pos)
                if best is None or h < best[0]: best = (h, pos)
    return best[1]

def _force(net, part, pos):
    '''force-directed refinement: again and again, move or swap the neighbouring pair that lowers the hop count most'''
    S = traffic(net, part); pos = pos.copy(); k = len(pos)
    while True:
        at = {tuple(p): i for i, p in enumerate(pos.tolist())}; best = (-1e-9, None)
        for i in range(k):
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                c = (int(pos[i, 0]) + dx, int(pos[i, 1]) + dy)
                if 0 <= c[0] < net.g and 0 <= c[1] < net.g:
                    d = _change(S, pos, k, i, c[0], c[1], at.get(c, -1))
                    if d < best[0]: best = (d, (i, c, at.get(c, -1)))
        if best[1] is None: return pos
        i, c, j = best[1]; old = pos[i].copy(); pos[i] = c
        if j >= 0: pos[j] = old
def l_hilbert_force(net, part, seed): return _force(net, part, hilbert(int(part.max()) + 1, net.g))
def l_spectral_force(net, part, seed): return _force(net, part, l_spectral(net, part, seed))

@njit(cache=False)
def _ga(S, g, k, pop, gens, seed):
    np.random.seed(seed); n = g * g; P = np.zeros((pop, n), np.int64); f = np.zeros(pop); pos = np.zeros((k, 2), np.int64)
    def fit(c):
        for i in range(k): pos[i, 0] = c[i] // g; pos[i, 1] = c[i] % g
        return _hops(S, pos)
    for i in range(pop): P[i] = np.random.permutation(n); f[i] = fit(P[i])
    for _ in range(gens):
        Q = np.zeros((pop, n), np.int64); h = np.zeros(pop)
        for i in range(pop):
            a, b = np.random.randint(pop), np.random.randint(pop); x = a if f[a] < f[b] else b
            a, b = np.random.randint(pop), np.random.randint(pop); y = a if f[a] < f[b] else b
            l, r = np.random.randint(n), np.random.randint(n)
            if l > r: l, r = r, l
            used = np.zeros(n, np.bool_); c = np.full(n, -1, np.int64)
            for q in range(l, r + 1): c[q] = P[x, q]; used[c[q]] = True
            t = 0
            for q in range(n):
                if c[q] < 0:
                    while used[P[y, t]]: t += 1
                    c[q] = P[y, t]; t += 1
            if np.random.random() < 0.5: u, v = np.random.randint(n), np.random.randint(n); z = c[u]; c[u] = c[v]; c[v] = z
            Q[i] = c; h[i] = fit(c)
        F = np.concatenate((f, h)); o = np.argsort(F)[:pop]; R = np.concatenate((P, Q)); P = R[o]; f = F[o]
    return P[0]
def l_genetic(net, part, seed):
    '''genetic placement in the style of EdgeMap. Its two goals (energy and communication cost) both grow with the hop count
    once the partition is fixed, so one goal is enough here.'''
    k = int(part.max()) + 1; c = _ga(traffic(net, part), net.g, k, 100, BUDGET // 100 - 1, seed)[:k]; return np.c_[c // net.g, c % net.g].astype(np.int64)

# CELL 5: our hop-aware loop
# ---------- own combination ----------
STEPS, ROUNDS, HEAT = 200000, 4, 3.0
def energy(net, part, pos): return score(net, part, pos)[0]
def hop_loop(net, part, pos, seed, hop_aware=True):
    '''HOP-AWARE LOOP: move neurons using the real distances between the placed cores, place the cores again, repeat. Keeps the best energy.'''
    steps, rounds, heat = STEPS, ROUNDS, HEAT; typical = float(np.mean(net.w)) * (E_R + E_T if hop_aware else 1.0)
    k = net.k; best = (energy(net, part, pos), part, pos)
    for r in range(rounds):
        t = typical * heat * (1 - r / rounds)
        part = move_neurons(net, best[1], dist_matrix(best[2], hop_aware), steps, t, t * 0.01, seed + r)
        part = renumber_keep(part, k)
        if part.max() + 1 < len(best[2]): pos = l_anneal(net, renumber(part), seed + r); part = renumber(part)
        else:
            a = _anneal(traffic(net, part), best[2], net.g, BUDGET, seed + r, 0.3, False); pos = a if energy(net, part, a) < energy(net, part, best[2]) else best[2]
        e = energy(net, part, pos)
        if e < best[0]: best = (e, part, pos)
    return best[1], best[2]
def renumber_keep(part, k): return part if len(np.unique(part)) == k else renumber(part)

# CELL 6: networks, the three kinds of input, and checks
def load(p):
    z = np.load(f'{NETS}/{p}.npz'); return {k: z[k] for k in z.files}

def build(z, i, scen, trans=None):
    '''scen: chip = input neurons sit on cores (as before); step = input comes from outside, one event per channel and step; change = only when the level changes'''
    off = np.cumsum([0] + SIZES); r = z['rates'][i]; E = []
    for l in range(5):
        K = z[f'mask{l}'][i]
        for s in range(SIZES[l]): E.append((int(off[l] + s), np.where(K[:, s])[0] + off[l + 1], float(r[off[l] + s])))
    if scen == 'chip': return Net(417, E, SIZES, r)
    hid = [(s - 64, d - 64, w) for s, d, w in E[64:]]; inp = [(-1, d - 64, w) for s, d, w in E[:64]]
    if scen == 'step': return Net(353, inp + hid, SIZES[1:], r[64:])
    first, tr = trans; ch = []                               # event rates: first[c, b] and tr[c, a, b]
    T = [set((d - 64).tolist()) for _, d, _ in E[:64]]
    for c in range(4):
        for b in range(16):
            ch.append((-1, sorted(T[c * 16 + b]), first[c, b]))
            for a in range(16):
                if a != b: ch.append((-1, sorted(T[c * 16 + a] | T[c * 16 + b]), tr[c, a, b]))   # cores holding the old or the new level must be told
    return Net(353, ch + hid, SIZES[1:], r[64:], greedy_edges=[e for e in inp + hid if e[2] > 0 and len(e[1])])
def transitions(w):
    n, _, T = w.shape; first = np.zeros((4, 16)); tr = np.zeros((4, 16, 16))
    for c in range(4):
        np.add.at(first[c], w[:, c, 0], 1); np.add.at(tr[c], (w[:, c, :-1].ravel(), w[:, c, 1:].ravel()), 1); np.fill_diagonal(tr[c], 0)
    return first / (n * T), tr / (n * T)

def slow_score(net, part, pos):
    '''the same cost written the plain way, to check the fast version'''
    en = ln = m = 0.0
    for s, d, w in net.edges:
        a = part[s] if s >= 0 else None; x, y = pos[a] if a is not None else (0, 0)
        for c in {int(part[v]) for v in d} - {a}:
            h = abs(x - pos[c][0]) + abs(y - pos[c][1]); en += w * (h * (E_R + E_T) + E_R); ln += w * (h * (L_R + L_T) + L_R); m += w
    return en, ln / m, en * ln / m, m

def index(meta, seed, level): return [i for i, m in enumerate(meta) if m['seed'] == seed and m['sparsity'] == level and m['state'] == ('dense' if level == 0 else 'fine-tuned')][0]
