"""
tabs_sim.py  -  Simulator for Paper 1:
"A Trust-Aware and Breach-Free Barrier Coverage Scheduling Scheme for
 Hybrid Static-Mobile Wireless Sensor Networks"

Discrete-time simulator (one round = `round_s` seconds).
Schemes compared on the SAME random world (paired design, same seed):

  OPT-BOUND  : max-flow upper bound on barrier lifetime (static, honest, k=1)
  DISJ       : Kumar et al. style - node-disjoint static barriers used one after another
  TRUST-EXCL : static rolling schedule, suspicious nodes excluded (SEC2-like idea)
  MOB-GAP    : hybrid rolling schedule, mobiles fill gaps, no trust, instant switch
  TABS       : proposed - trust-aware weights, mobile stand-ins, make-before-break
  TABS-noMBB : ablation - TABS without make-before-break
  TABS-noSI  : ablation - TABS without mobile stand-ins

Only numpy, scipy and networkx are needed (all pre-installed in Google Colab).
"""
import math, time, copy
import numpy as np
import networkx as nx
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.optimize import linear_sum_assignment

INF = float("inf")

DEFAULT = dict(
    # ---------------- network ----------------
    L=1000.0, W=100.0,          # belt length and width (m)
    n=400,                      # static sensors
    m=20,                       # mobile sensors
    Rs=15.0,                    # sensing radius (m)
    E0=50.0,                    # mean static battery, in active rounds
    life_var=0.2,               # battery heterogeneity: E0*(1 +/- life_var)
    deploy="uniform",           # "uniform" or "line" (line-based air drop)
    line_sigma=20.0,            # std of y-offset for line deployment (m)
    # ---------------- mobile sensors ----------------
    v=1.0,                      # speed (m/s)
    round_s=60.0,               # seconds per round
    eps_mv=0.05,                # energy per metre moved (same unit as 1 active round)
    Em=150.0,                   # mobile battery
    n_depots=4,                 # depots along the top edge
    mob_reserve=10.0,           # energy a mobile must keep after travelling
    # ---------------- attack ----------------
    rho=0.10,                   # fraction of static sensors compromised
    p_drop=0.7,                 # prob. a misbehaving node does not report
    p_miss=0.05,                # natural miss prob. of honest sensors
    onoff_T=100,                # misbehaviour starts uniformly in [0, onoff_T] rounds
    drain=1.0,                  # energy drain factor of misbehaving nodes (battery attack)
    # ---------------- trust ----------------
    probes=3,                   # test crossings per round (trust evidence)
    theta=0.6,                  # suspicion threshold on honesty probability
    trust_prior=0.1,            # prior prob. that a node is compromised (assumed)
    trust_pm=0.05,              # assumed miss prob. of honest nodes
    trust_pd=0.5,               # assumed drop prob. of compromised nodes (true p_drop unknown)
    trust_decay=1.0,            # forgetting factor applied to alpha, beta every round (1.0 = no forgetting)
    # ---------------- planner ----------------
    lam=0.5,                    # weight of residual-energy term
    c0=0.1,                     # base cost per static node
    mob_cost=1.0,               # cost per mobile post in path weight
    gap_max_mob=2,              # max mobiles per gap edge
    boundary_rule="ceil",       # "ceil": k = ceil(x/2Rs) (original); "min": k = max(0, ceil((x-Rs)/2Rs))
    # ---------------- evaluation ----------------
    horizon=300,                # mission horizon for horizon metrics (rounds)
    T_max=3000,                 # hard stop
    n_lines=300,                # random intruder lines for detection estimate
    seed=0,
)

SCHEMES = ["DISJ", "TRUST-EXCL", "MOB-GAP", "TABS", "TABS-noMBB", "TABS-noSI"]

FLAGS = {
    "TRUST-EXCL": dict(trust=True,  mobile=False, standin=False, mbb=False),
    "MOB-GAP":    dict(trust=False, mobile=True,  standin=False, mbb=False),
    "TABS":       dict(trust=True,  mobile=True,  standin=True,  mbb=True),
    "TABS-noMBB": dict(trust=True,  mobile=True,  standin=True,  mbb=False),
    "TABS-noSI":  dict(trust=True,  mobile=True,  standin=False, mbb=True),
    # extra baseline (not in SCHEMES, so earlier experiments are unchanged): mobile gap filling with trust exclusion
    "MOB-TRUST":  dict(trust=True,  mobile=True,  standin=False, mbb=False),
}


# =====================================================================
#  World: everything random that must be identical for all schemes
# =====================================================================
class World:
    def __init__(self, **kw):
        p = dict(DEFAULT); p.update(kw); self.p = p
        rng = np.random.default_rng(p["seed"])
        n, L, W = p["n"], p["L"], p["W"]
        if p["deploy"] == "line":
            y = np.clip(W / 2 + rng.normal(0, p["line_sigma"], n), 0, W)
        else:
            y = rng.uniform(0, W, n)
        self.pos = np.column_stack([rng.uniform(0, L, n), y])
        # whole numbers of rounds, so the simulator and the max-flow bound count energy identically
        self.life = np.round(p["E0"] * (1 + rng.uniform(-p["life_var"], p["life_var"], n)))
        k = int(round(p["rho"] * n))
        self.comp = np.zeros(n, bool)
        self.comp[rng.choice(n, k, replace=False)] = True
        self.comp_start = np.where(self.comp, rng.integers(0, p["onoff_T"] + 1, n), 10**9)
        m = p["m"]
        dx = L / (p["n_depots"] + 1)
        depots = np.array([[dx * (i + 1), W + 10.0] for i in range(p["n_depots"])])
        self.mob_pos0 = depots[np.arange(m) % p["n_depots"]].astype(float) if m else np.zeros((0, 2))
        # fixed random intruder lines (common random numbers)
        self.lines = np.column_stack([rng.uniform(0, L, p["n_lines"]), rng.uniform(0, L, p["n_lines"])])
        self._build_pairs()

    def _build_pairs(self):
        """All static pairs that can be joined directly (d<=2Rs) or by <=gap_max_mob mobiles."""
        p = self.p; Rs = p["Rs"]
        rmax = 2 * Rs * (p["gap_max_mob"] + 1)
        tree = cKDTree(self.pos)
        pr = np.array(sorted(tree.query_pairs(rmax)), dtype=int).reshape(-1, 2)
        d = np.linalg.norm(self.pos[pr[:, 0]] - self.pos[pr[:, 1]], axis=1) if len(pr) else np.zeros(0)
        k = np.where(d <= 2 * Rs, 0, np.ceil(d / (2 * Rs)) - 1).astype(int)
        keep = k <= p["gap_max_mob"]
        self.pairs, self.pair_k = pr[keep], k[keep]
        x = self.pos[:, 0]
        if p["boundary_rule"] == "min":       # minimal count: last post may stand Rs inside the boundary
            self.kL = np.maximum(0, np.ceil((x - Rs) / (2 * Rs))).astype(int)
            self.kR = np.maximum(0, np.ceil((p["L"] - x - Rs) / (2 * Rs))).astype(int)
        else:
            self.kL = np.where(x <= Rs, 0, np.ceil(x / (2 * Rs))).astype(int)            # mobiles to left edge
            self.kR = np.where(x >= p["L"] - Rs, 0, np.ceil((p["L"] - x) / (2 * Rs))).astype(int)

    # ----- reference values -----
    def static_graph(self, nodes=None):
        Rs, L = self.p["Rs"], self.p["L"]
        idx = np.arange(len(self.pos)) if nodes is None else np.asarray(nodes)
        G = nx.Graph(); G.add_nodes_from(["a", "b"]); G.add_nodes_from(idx.tolist())
        sel = set(idx.tolist())
        for (u, v), k in zip(self.pairs, self.pair_k):
            if k == 0 and u in sel and v in sel:
                G.add_edge(int(u), int(v))
        for i in idx:
            if self.pos[i, 0] <= Rs: G.add_edge("a", int(i))
            if self.pos[i, 0] >= L - Rs: G.add_edge(int(i), "b")
        return G

    def opt_bound(self):
        """Optimal barrier lifetime for static honest nodes, k=1 (max-flow, node capacity = battery)."""
        G = self.static_graph()
        D = nx.DiGraph()
        for v in G.nodes:
            if v in ("a", "b"): continue
            D.add_edge(("i", v), ("o", v), capacity=float(self.life[v]))
        def node_in(v): return "a" if v == "a" else ("b" if v == "b" else ("i", v))
        def node_out(v): return "a" if v == "a" else ("b" if v == "b" else ("o", v))
        for u, v in G.edges:
            D.add_edge(node_out(u), node_in(v), capacity=INF)
            D.add_edge(node_out(v), node_in(u), capacity=INF)
        if "a" not in D or "b" not in D: return 0.0
        return float(nx.maximum_flow_value(D, "a", "b"))


# =====================================================================
#  Coverage helpers
# =====================================================================
def barrier_ok(P, Rs, L):
    if len(P) == 0: return False
    tree = cKDTree(P)
    pr = tree.query_pairs(2 * Rs + 1e-9, output_type="ndarray")
    n = len(P); parent = np.arange(n)
    def f(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    for u, v in pr:
        ru, rv = f(u), f(v)
        if ru != rv: parent[ru] = rv
    left = {f(i) for i in np.where(P[:, 0] <= Rs + 1e-9)[0]}
    right = {f(i) for i in np.where(P[:, 0] >= L - Rs - 1e-9)[0]}
    return len(left & right) > 0


def min_comp_cut(P, comp, Rs, L):
    """Smallest number of misbehaving active sensors a worst-case intruder must pass.
    0 = a gap exists (no barrier), inf = honest sensors alone form a barrier."""
    if not barrier_ok(P, Rs, L): return 0
    if not comp.any(): return INF
    if barrier_ok(P[~comp], Rs, L): return INF
    D = nx.DiGraph()
    for i in range(len(P)):
        D.add_edge(("i", i), ("o", i), capacity=1.0 if comp[i] else INF)
        if P[i, 0] <= Rs: D.add_edge("a", ("i", i), capacity=INF)
        if P[i, 0] >= L - Rs: D.add_edge(("o", i), "b", capacity=INF)
    for u, v in cKDTree(P).query_pairs(2 * Rs + 1e-9):
        D.add_edge(("o", u), ("i", v), capacity=INF); D.add_edge(("o", v), ("i", u), capacity=INF)
    return nx.maximum_flow_value(D, "a", "b")


def seg_hits(P, lines, W, Rs):
    """Boolean matrix (n_lines x n_points): line from (x0,W) to (x1,0) passes within Rs."""
    if len(P) == 0: return np.zeros((len(lines), 0), bool)
    A = np.column_stack([lines[:, 0], np.full(len(lines), W)])
    B = np.column_stack([lines[:, 1], np.zeros(len(lines))])
    AB = B - A
    AP = P[None, :, :] - A[:, None, :]
    t = np.clip((AP * AB[:, None, :]).sum(-1) / (AB ** 2).sum(-1)[:, None], 0, 1)
    C = A[:, None, :] + t[..., None] * AB[:, None, :]
    return np.linalg.norm(P[None] - C, axis=-1) <= Rs


# =====================================================================
#  One scheme run
# =====================================================================
class Run:
    def __init__(self, world, scheme, trace_nodes=0):
        self.w, self.s, p = world, scheme, world.p
        self.p = p
        self.f = FLAGS.get(scheme, {})
        n, m = p["n"], p["m"]
        self.rem = world.life.copy()
        self.alpha = np.zeros(n); self.beta = np.zeros(n)
        self.mob_pos = world.mob_pos0.copy(); self.mob_E = np.full(m, p["Em"])
        self.mob_busy = np.zeros(m, bool)
        self.mob_dist = np.zeros(m)
        self.rng = np.random.default_rng(p["seed"] * 7919 + 17)   # same probes stream for all schemes
        self.step_m = p["v"] * p["round_s"]
        self.H_plan = int(math.ceil((p["L"] + p["W"]) / self.step_m)) + 2
        self.cache = {}
        self.plan_times = []
        self.n_switch = 0
        self.flag_round = np.full(n, -1)
        self.trace_nodes = trace_nodes
        self.trace = []

    # ---------- trust ----------
    def tau(self, idx=None):
        """Bayesian honesty probability h_i = P(node honest | reports, silences).
        Two-hypothesis model: honest nodes report with prob 1-trust_pm,
        compromised nodes with prob 1-trust_pd (assumed values, not the true p_drop)."""
        p = self.p
        a = self.alpha if idx is None else self.alpha[idx]
        b = self.beta if idx is None else self.beta[idx]
        llr = a * math.log((1 - p["trust_pm"]) / (1 - p["trust_pd"])) + b * math.log(p["trust_pm"] / p["trust_pd"])
        prior = math.log(p["trust_prior"] / (1 - p["trust_prior"]))
        return 1.0 / (1.0 + np.exp(np.clip(prior - llr, -50, 50)))

    def suspicious(self):
        return self.tau() < self.p["theta"]

    # ---------- planning ----------
    def node_weight(self, use_trust):
        p = self.p
        remf = np.clip(self.rem / p["E0"], 0.05, None)
        w = p["c0"] + p["lam"] / remf
        if use_trust: w = w - np.log(self.tau())
        return w

    def plan(self, t, min_rem=1.0, allow_mobile=True):
        t0 = time.perf_counter()
        p, w_ = self.p, self.w
        n = p["n"]
        ok = self.rem >= min_rem
        if self.f.get("trust"): ok &= ~self.suspicious()
        wn = self.node_weight(self.f.get("trust", False))
        free = np.where(~self.mob_busy)[0]
        use_mob = allow_mobile and self.f.get("mobile") and len(free) > 0
        rows, cols, vals, kk = [], [], [], []
        pr, pk = w_.pairs, w_.pair_k
        sel = ok[pr[:, 0]] & ok[pr[:, 1]] & ((pk == 0) | use_mob)
        u, v, k = pr[sel, 0], pr[sel, 1], pk[sel]
        wt = (wn[u] + wn[v]) / 2 + k * p["mob_cost"]
        rows += [u, v]; cols += [v, u]; vals += [wt, wt]
        a, b = n, n + 1
        kL, kR = w_.kL, w_.kR
        for kx, side in ((kL, "L"), (kR, "R")):
            s2 = ok & ((kx == 0) | (use_mob & (kx <= p["gap_max_mob"])))
            idx = np.where(s2)[0]
            wt2 = wn[idx] / 2 + kx[idx] * p["mob_cost"]
            if side == "L":
                rows += [np.full(len(idx), a)]; cols += [idx]; vals += [wt2]
            else:
                rows += [idx]; cols += [np.full(len(idx), b)]; vals += [wt2]
        R = np.concatenate(rows); C = np.concatenate(cols); V = np.maximum(np.concatenate(vals), 1e-9)
        M = coo_matrix((V, (R, C)), shape=(n + 2, n + 2)).tocsr()
        dist, pred = dijkstra(M, directed=True, indices=a, return_predecessors=True)
        self.plan_times.append(time.perf_counter() - t0)
        if not np.isfinite(dist[b]):
            return None
        path = []; x = b
        while x != a:
            path.append(x); x = pred[x]
        path = path[::-1][:-1]                      # static ids in order, without a and b
        posts = self._posts_for_path(path)
        if posts and not use_mob:
            return None
        bar = dict(static=list(path), replaced=set(), posts=[])
        if posts:
            assign = self._assign(posts, t)
            if assign is None:
                return self.plan(t, min_rem, allow_mobile=False) if allow_mobile else None
            bar["posts"] = assign
        return bar

    def _posts_for_path(self, path):
        p = self.p; Rs = p["Rs"]; P = self.w.pos
        posts = []
        if not path: return posts
        x0, y0 = P[path[0]]
        k = int(self.w.kL[path[0]])
        xe = Rs if p["boundary_rule"] == "min" else 0.0          # x of the last post on the left
        posts += [np.array([xe if j == k else x0 - (x0 - xe) * j / k, y0]) for j in range(1, k + 1)] if k else []
        for u, v in zip(path[:-1], path[1:]):
            d = np.linalg.norm(P[u] - P[v])
            if d > 2 * Rs:
                k = int(math.ceil(d / (2 * Rs)) - 1)
                posts += [P[u] + (P[v] - P[u]) * j / (k + 1) for j in range(1, k + 1)]
        x1, y1 = P[path[-1]]
        k = int(self.w.kR[path[-1]])
        xe = p["L"] - Rs if p["boundary_rule"] == "min" else p["L"]
        posts += [np.array([xe if j == k else x1 + (xe - x1) * j / k, y1]) for j in range(1, k + 1)] if k else []
        return posts

    def _assign(self, posts, t, depart=None):
        p = self.p
        free = np.where(~self.mob_busy)[0]
        if len(free) < len(posts): return None
        Pp = np.array(posts)
        D = np.linalg.norm(self.mob_pos[free][:, None, :] - Pp[None], axis=-1)
        need = p["eps_mv"] * D + p["mob_reserve"]
        cost = np.where(self.mob_E[free][:, None] >= need, D, 1e12)
        r, c = linear_sum_assignment(cost)
        if (cost[r, c] >= 1e12).any(): return None
        out = []
        for ri, ci in zip(r, c):
            j = int(free[ri])
            self.mob_busy[j] = True
            out.append(dict(mob=j, xy=Pp[ci].copy(), depart=None, arrive=None, replaces=None))
        if depart is not None:
            for q in out: self._dispatch(q, depart)
        return out

    def _dispatch(self, q, depart):
        j = q["mob"]
        d = float(np.linalg.norm(self.mob_pos[j] - q["xy"]))
        q["depart"] = depart
        q["arrive"] = depart + int(math.ceil(d / self.step_m))
        self.mob_E[j] -= self.p["eps_mv"] * d
        self.mob_dist[j] += d
        self.mob_pos[j] = q["xy"]             # position updated at departure (arrival tracked by time)

    def _travel_rounds(self, bar):
        return max([int(math.ceil(np.linalg.norm(self.mob_pos[q["mob"]] - q["xy"]) / self.step_m))
                    for q in bar["posts"]] or [0])

    def _release(self, bar):
        if bar is None: return
        for q in bar["posts"]:
            self.mob_busy[q["mob"]] = False

    # ---------- state queries ----------
    def _broken(self, bar, t):
        if bar is None: return True
        st = [i for i in bar["static"] if i not in bar["replaced"]]
        if any(self.rem[i] <= 0 for i in st): return True
        return any(self.mob_E[q["mob"]] <= 0 for q in bar["posts"] if q["arrive"] is not None and q["arrive"] <= t)

    def _complete(self, bar, t):
        return all(q["arrive"] is not None and q["arrive"] <= t for q in bar["posts"])

    def _active(self, cur, t):
        st, mob = [], []
        if cur is not None:
            st = [i for i in cur["static"] if i not in cur["replaced"] and self.rem[i] > 0]
            mob = [q["mob"] for q in cur["posts"] if q["arrive"] is not None and q["arrive"] <= t and self.mob_E[q["mob"]] > 0]
        return st, mob

    # ---------- metrics ----------
    def _metrics(self, st, mob, mis):
        key = (tuple(sorted(st)), tuple(sorted(mob)), tuple(sorted(i for i in st if mis[i])))
        if key in self.cache: return self.cache[key]
        p = self.p; Rs, L, W = p["Rs"], p["L"], p["W"]
        P = np.vstack([self.w.pos[st].reshape(-1, 2), self.mob_pos[mob].reshape(-1, 2)])
        comp = np.array([mis[i] for i in st] + [False] * len(mob), bool)
        ok = barrier_ok(P, Rs, L)
        if not ok:
            res = (False, 0.0, 0.0)
        else:
            rep = np.where(comp, 1 - p["p_drop"], 1 - p["p_miss"])
            hits = seg_hits(P, self.w.lines, W, Rs)
            miss = np.where(hits, 1 - rep[None, :], 1.0).prod(axis=1)
            det_r = float(np.mean(1 - miss))
            c = min_comp_cut(P, comp, Rs, L)
            det_w = 1.0 if c == INF else 1 - p["p_drop"] ** c
            res = (True, det_r, det_w)
        self.cache[key] = res
        return res

    # ---------- main loop ----------
    def run(self):
        p, w = self.p, self.w
        t = 0
        cur = nxt = None
        switch_at = None
        disj = None
        if self.s == "DISJ":
            G = w.static_graph()
            try:
                disj = [ [x for x in path if x not in ("a", "b")] for path in nx.node_disjoint_paths(G, "a", "b")]
            except (nx.NetworkXNoPath, nx.NetworkXError):
                disj = []
            disj.sort(key=len)
        rec_ok, rec_r, rec_w = [], [], []
        death = None
        while t < p["T_max"]:
            mis = w.comp & (t >= w.comp_start)
            # ---------------- scheduling decisions ----------------
            if self.s == "DISJ":
                if self._broken(cur, t):
                    cur = dict(static=disj.pop(0), replaced=set(), posts=[]) if disj else None
                    if cur is not None: self.n_switch += 1
            else:
                f = self.f
                tau = self.tau()
                # trust reactions on the active barrier
                if f.get("trust") and cur is not None:
                    st_live = [i for i in cur["static"] if i not in cur["replaced"]]
                    pending = {q["replaces"] for q in cur["posts"] if q["replaces"] is not None}
                    bad = [i for i in st_live if tau[i] < p["theta"] and i not in pending]
                    if f.get("standin"):
                        unresolved = []
                        for i in bad:                         # send a mobile stand-in to each suspicious node
                            q = self._assign([w.pos[i].copy()], t, depart=t)
                            if q is None:
                                unresolved.append(i)
                            else:
                                q[0]["replaces"] = i; cur["posts"].append(q[0])
                        bad = unresolved
                    if bad and nxt is None:
                        if f.get("mbb"):
                            nxt = self.plan(t, min_rem=2)
                            if nxt is not None:
                                for q in nxt["posts"]: self._dispatch(q, t)
                                switch_at = t
                        else:
                            self._release(cur); cur = None
                # finished stand-ins replace their node
                if cur is not None:
                    for q in cur["posts"]:
                        if q["replaces"] is not None and q["arrive"] is not None and q["arrive"] <= t:
                            cur["replaced"].add(q["replaces"])
                # proactive preparation (make-before-break)
                if f.get("mbb") and cur is not None and nxt is None and not self._broken(cur, t):
                    st_live = [i for i in cur["static"] if i not in cur["replaced"]]
                    mr = min([self.rem[i] for i in st_live] or [INF])
                    if mr <= self.H_plan:
                        nxt = self.plan(t, min_rem=mr + 2)
                        if nxt is not None:
                            switch_at = t + int(mr) - 1
                            for q in nxt["posts"]:
                                tr = int(math.ceil(np.linalg.norm(self.mob_pos[q["mob"]] - q["xy"]) / self.step_m))
                                q["depart"] = max(t, switch_at - tr)   # dispatched later, reserved now
                # dispatch reserved mobiles whose departure time has come
                if nxt is not None:
                    for q in nxt["posts"]:
                        if q["arrive"] is None and q["depart"] is not None and (q["depart"] <= t or self._broken(cur, t)):
                            self._dispatch(q, t)
                # switch
                if nxt is not None and self._complete(nxt, t) and (t >= (switch_at or 0) or self._broken(cur, t)):
                    self._release(cur); cur, nxt, switch_at = nxt, None, None
                    self.n_switch += 1
                if self._broken(cur, t) and nxt is None:
                    self._release(cur)
                    cur = self.plan(t, min_rem=1)
                    if cur is not None:
                        for q in cur["posts"]: self._dispatch(q, t)
                        self.n_switch += 1
            if cur is None and nxt is None:
                death = t; break
            # ---------------- measurement ----------------
            st, mob = self._active(cur, t)
            # during make-before-break both barriers are awake only if next is complete;
            # next static nodes wake at the switch, so only `cur` is counted as active here.
            ok, dr, dw = self._metrics(st, mob, mis)
            rec_ok.append(ok); rec_r.append(dr); rec_w.append(dw)
            # ---------------- energy ----------------
            st_arr = np.array(st, int)
            if len(st_arr):
                self.rem[st_arr] -= np.where(mis[st_arr], p["drain"], 1.0)
            if mob: self.mob_E[np.array(mob)] -= 1.0
            # ---------------- trust evidence (test crossings) ----------------
            if p["trust_decay"] < 1.0:          # exponential forgetting of old evidence (all sensors)
                self.alpha *= p["trust_decay"]; self.beta *= p["trust_decay"]
            if len(st_arr) and p["probes"] > 0:
                lines = np.column_stack([self.rng.uniform(0, p["L"], p["probes"]),
                                         self.rng.uniform(0, p["L"], p["probes"])])
                hit = seg_hits(w.pos[st_arr], lines, p["W"], p["Rs"])
                rep_p = np.where(mis[st_arr], 1 - p["p_drop"], 1 - p["p_miss"])
                u = self.rng.random(hit.shape)
                reported = hit & (u < rep_p[None, :])
                self.alpha[st_arr] += reported.sum(0)
                self.beta[st_arr] += (hit & ~reported).sum(0)
                newly = (self.tau(st_arr) < p["theta"]) & (self.flag_round[st_arr] < 0)
                self.flag_round[st_arr[newly]] = t
            if self.trace_nodes:
                ev = (self.alpha + self.beta) >= 1
                h = self.tau()
                cm, hm = w.comp & mis & ev, ~w.comp & ev
                self.trace.append(dict(round=t,
                    h_comp=float(h[cm].mean()) if cm.any() else np.nan,
                    h_honest=float(h[hm].mean()) if hm.any() else np.nan,
                    flagged_comp=float((h[cm] < p["theta"]).mean()) if cm.any() else np.nan,
                    flagged_honest=float((h[hm] < p["theta"]).mean()) if hm.any() else np.nan))
            t += 1
        if death is None: death = t
        return self._summary(death, np.array(rec_ok, bool), np.array(rec_r), np.array(rec_w))

    def _summary(self, death, ok, dr, dw):
        p, w = self.p, self.w
        H = p["horizon"]
        # rounds before the first complete barrier are initial deployment, reported separately
        first = int(np.argmax(ok)) if ok.any() else len(ok)
        setup = first
        ok, dr, dw = ok[first:], dr[first:], dw[first:]
        def horizon_mean(x):
            y = np.zeros(H); k = min(H, len(x)); y[:k] = x[:k]; return float(y.mean())
        ev = (self.alpha + self.beta) >= 3
        tau = self.tau(); flag = tau < p["theta"]
        compm = w.comp & (w.comp_start < death)
        tp = (flag & compm & ev).sum(); fn = (~flag & compm & ev).sum()
        fp = (flag & ~w.comp & ev).sum(); tn = (~flag & ~w.comp & ev).sum()
        delays = (self.flag_round - w.comp_start)[compm & (self.flag_round >= 0)]
        delays = delays[delays >= 0]
        if not self.f.get("trust"):          # trust metrics only mean something for trust-aware schemes
            tp = fn = fp = tn = 0; delays = np.array([])
        return dict(
            scheme=self.s, lifetime=int(death), setup_rounds=int(setup),
            breach_rounds=int((~ok).sum()), breach_ratio=float((~ok).mean()) if len(ok) else 1.0,
            det_rand_life=float(dr.mean()) if len(dr) else 0.0,
            det_wc_life=float(dw.mean()) if len(dw) else 0.0,
            det_rand_H=horizon_mean(dr), det_wc_H=horizon_mean(dw),
            mob_dist_total=float(self.mob_dist.sum()), mob_dist_max=float(self.mob_dist.max()) if len(self.mob_dist) else 0.0,
            energy_static=float((w.life - np.maximum(self.rem, 0)).sum()),
            energy_mobile=float((p["Em"] - np.maximum(self.mob_E, 0)).sum()) if p["m"] else 0.0,
            n_switch=int(self.n_switch),
            plan_ms=float(np.mean(self.plan_times) * 1000) if self.plan_times else 0.0,
            trust_tpr=float(tp / (tp + fn)) if tp + fn else np.nan,
            trust_fpr=float(fp / (fp + tn)) if fp + tn else np.nan,
            detect_delay=float(delays.mean()) if len(delays) else np.nan,
        )


def run_all(params, schemes=SCHEMES, with_opt=True):
    """Run every scheme on the same world. Returns a list of result dicts."""
    w = World(**params)
    out = []
    if with_opt:
        t0 = time.perf_counter()
        out.append(dict(scheme="OPT-BOUND", lifetime=w.opt_bound(), plan_ms=(time.perf_counter() - t0) * 1000))
    for s in schemes:
        r = Run(w, s).run()
        out.append(r)
    for r in out:
        r.update({k: params.get(k, DEFAULT[k]) for k in DEFAULT})
    return out
