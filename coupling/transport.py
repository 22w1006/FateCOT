"""Joint growth and transport fit followed by transport refinement at fixed growth."""

import ctypes
import math
import subprocess
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from numpy.ctypeslib import ndpointer
from scipy import sparse
from scipy.optimize import minimize

from utils import write_json

from .utils_ot import COTFrame, build_clone_supervision, elastic_energy, initialize_affine, row_mass

TAU, KAPPA = 1.0, 0.1


def feature_dot(a, b):
    return float(a.data @ b[a.row, a.col])


def compile_oracle(folder, name="oracle"):
    """Build the native pricing routine in the caller's cache directory."""
    library = folder / f"{name}.so"
    source = Path(__file__).resolve().parent / "native" / f"{name}.cpp"
    if not library.exists() or source.stat().st_mtime > library.stat().st_mtime:
        tmp = library.with_suffix(".tmp.so")
        subprocess.run(
            [
                "g++",
                "-O3",
                "-march=native",
                "-std=c++17",
                "-shared",
                "-fPIC",
                "-I",
                str(source.parent / "vendor"),
                str(source),
                "-o",
                str(tmp),
            ],
            check=True,
        )
        tmp.replace(library)
    return library


class Joint:
    """Optimize the plan with a free row mass under per-clone terminal budgets."""

    def __init__(self, left, right, h, known, lap, kernel, library, *, clone_lambda):
        self.n, self.m = len(left), len(right)
        self.lap, self.kernel = lap, kernel
        self.known = known
        # Full prior (formerly beta=1). Keep the published floating-point operation order.
        self.reference = 1 + (h - 1)
        ids = np.intersect1d(left[left >= 0], right[right >= 0])
        rows = [np.flatnonzero(left == c) for c in ids]
        targets = [np.flatnonzero(right == c) for c in ids]
        self.budget = np.array([len(js) for js in targets])
        self.clone_lambda = np.asarray(clone_lambda, dtype=float)
        if self.clone_lambda.shape != self.budget.shape or not np.all(
            np.isfinite(self.clone_lambda) & (self.clone_lambda > 0)
        ):
            raise ValueError("Expected one finite positive MMD coefficient per shared clone")
        self.group = np.zeros(len(left), dtype=np.int32)
        for k, idx in enumerate(rows, 1):
            self.group[idx] = k
        i = np.concatenate(rows)
        self.aggregate = sparse.csr_matrix(
            (1 / self.budget[self.group[i] - 1], (self.group[i] - 1, i)), shape=(len(ids), self.n)
        )
        j = np.concatenate(targets)
        group = np.repeat(np.arange(len(ids)), self.budget)
        self.target = sparse.csr_matrix(
            (1 / self.budget[group], (group, j)), shape=(len(ids), self.m)
        )
        self.scale = math.lcm(100, *[len(idx) for idx in rows])
        units = np.zeros(len(left), dtype=np.int64)
        self.clone_rows = rows
        for indices, budget in zip(rows, self.budget):
            units[indices[0]] = budget * self.scale
        self.free = np.ascontiguousarray(~known, dtype=np.int32)
        self.supply = np.r_[
            units, np.full(self.m, -self.scale, dtype=np.int64), self.m * self.scale - units.sum()
        ]
        # Fixed row supplies plus one pooled row of freely assignable descendants.
        pool_units = self.supply[-1]
        self.mandatory = np.flatnonzero(units > 0)
        count = len(self.mandatory)
        required = units[self.mandatory]
        self.anchor_group = self.group[self.mandatory]
        self.balanced_supply = np.r_[required, pool_units, self.supply[self.n : -1], np.int64(0)]
        self.no_extra = np.zeros(count + 1, dtype=np.int32)
        cuts = np.union1d(
            np.r_[0, required.cumsum(), self.m * self.scale], np.arange(self.m + 1) * self.scale
        )
        keys = (
            np.searchsorted(np.r_[required.cumsum(), self.m * self.scale], cuts[:-1], side="right")
            * self.m
            + cuts[:-1] // self.scale
        )
        for idx, js in zip(rows, targets):
            supply_rows = idx[:1]
            keys = np.r_[
                keys, (np.searchsorted(self.mandatory, supply_rows)[:, None] * self.m + js).ravel()
            ]
        self.feasible = np.unique(np.r_[keys, count * self.m + np.arange(self.m)])
        self.support = self.feasible
        self.old_prices = None
        self.lib = ctypes.CDLL(str(library))
        d = ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        i32 = ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
        i64 = ndpointer(dtype=np.int64, flags="C_CONTIGUOUS")
        I = ctypes.c_int
        self.lib.restricted.argtypes = [I, I, I, i64, d, i64, i32, ctypes.c_int64, d, d, d]
        self.lib.pooled.argtypes = [I, I, d, d, i32, d, i32]
        self.lib.candidates.argtypes = [I, I, d, d, i32, d, d, I, I, i32]

    def oracle(self, cost, offset, change, required_cost=None):
        if required_cost is None:
            required_cost = (
                cost
                if len(self.mandatory) == self.n
                else np.ascontiguousarray(cost[self.mandatory])
            )
        # Linearized cost of sending a unit from a clone to each target.
        required_cost = required_cost + offset[self.mandatory, None]
        contributors = np.broadcast_to(self.mandatory[:, None], required_cost.shape).copy()
        for idx in self.clone_rows:
            if len(idx) == 1:
                continue
            group = np.searchsorted(self.mandatory, idx[0])
            for row in idx[1:]:
                price = cost[row] + offset[row]
                use = price < required_cost[group]
                required_cost[group, use] = price[use]
                contributors[group, use] = row
        n, m = len(self.mandatory), self.m
        pooled = np.empty(m)
        winner = np.empty(m, dtype=np.int32)
        self.lib.pooled(self.n, m, cost, offset, self.free, pooled, winner)
        # Fixed supplies make row offsets constant on the mandatory part.
        # Every unit assigned through the pooled row goes to the cheapest
        # eligible original row for its column, priced including its offset.
        correction = np.vstack((np.zeros(m), change))
        f = np.zeros(n + 1)
        g = pooled.copy()
        if self.old_prices is not None:
            g += self.old_prices
        keys = self.support
        for it in range(100):
            k = 6 if it == 0 else 3
            columns = np.empty((n, k), dtype=np.int32)
            self.lib.candidates(
                n, m, required_cost, correction, self.anchor_group, f, g, k, int(it == 0), columns
            )
            ii, kk = np.nonzero(columns >= 0)
            if not len(ii) and it:
                break
            keys = np.union1d(keys, ii.astype(np.int64) * m + columns[ii, kk])
            rr, cc = np.divmod(keys, m)
            regular = rr < n
            edge_cost = np.empty(len(keys))
            edge_cost[regular] = (
                required_cost[rr[regular], cc[regular]]
                + correction[self.anchor_group[rr[regular]], cc[regular]]
            )
            edge_cost[~regular] = pooled[cc[~regular]]
            flow = np.empty(len(keys))
            if self.lib.restricted(
                n + 1,
                m,
                len(keys),
                keys,
                edge_cost,
                self.balanced_supply,
                self.no_extra,
                self.scale,
                flow,
                f,
                g,
            ):
                raise ArithmeticError("Infeasible pooled transportation LP")
            if it in (12, 40):
                print("pricing round", it, "support", len(keys), flush=True)
        else:
            raise RuntimeError("No full graph pricing certificate")
        self.old_prices = g + f[-1] - pooled
        active = flow > 0
        self.support = np.union1d(self.feasible, keys[active])
        dual = (self.balanced_supply[: n + 1] / self.scale) @ f + g.sum()
        cert = (flow @ edge_cost - dual) / m + 2.1e-7
        if not -1e-8 < cert < 5e-7:
            raise ArithmeticError(f"Pooled oracle gap {cert}")
        i = rr[active].copy()
        j = cc[active]
        is_pool = i == n
        i[~is_pool] = contributors[i[~is_pool], j[~is_pool]]
        i[is_pool] = winner[j[is_pool]]
        return sparse.csr_matrix((flow[active], (i, j)), shape=cost.shape), float(cert)

    def parts(self, plan, cost):
        p = plan.tocoo()
        transport = feature_dot(p, cost) / self.m
        g = row_mass(plan)
        e = (self.aggregate @ plan - self.target).tocoo()
        # Weight one side of the quadratic form. The Gram matrix, oracle
        # gradient and duality gap all consume this same kernel product.
        ek = e.tocsr() @ self.kernel
        ek *= self.clone_lambda[:, None]
        return transport, g, e, ek

    def solve(self, cost, start=None, updates=30, tolerance=1e-5):
        # Each quadratic is represented exactly on the hull of feasible atoms.
        required_cost = (
            cost if len(self.mandatory) == self.n else np.ascontiguousarray(cost[self.mandatory])
        )
        clones = len(self.budget)
        if start is None:
            start, _ = self.oracle(
                cost, np.zeros(self.n), np.zeros((clones, self.m)), required_cost
            )
        atoms = []
        costs = []
        growth = []
        residual = []
        products = []
        gram = np.zeros((0, 0))

        def add(plan):
            nonlocal gram
            transport, g, e, ek = self.parts(plan, cost)
            delta = g - self.reference
            lap_g = self.lap @ g
            cross = [
                feature_dot(other, ek) / clones
                + TAU * ((other_g - self.reference) @ delta) / self.n
                + KAPPA * other_g @ lap_g
                for other, other_g in zip(residual, growth)
            ]
            diagonal = (
                feature_dot(e, ek) / clones + TAU * (delta @ delta) / self.n + KAPPA * g @ lap_g
            )
            gram = np.block([[gram, np.asarray(cross)[:, None]], [np.array([cross + [diagonal]])]])
            atoms.append(plan)
            costs.append(transport)
            growth.append(g)
            residual.append(e)
            products.append(ek)

        add(start)
        weights = np.ones(1)
        history = []
        for it in range(updates + 1):
            costs_array = np.array(costs)
            if it:

                def objective(w):
                    gw = gram @ w
                    return w @ costs_array + w @ gw, costs_array + 2 * gw

                opt = minimize(
                    objective,
                    weights,
                    jac=True,
                    method="SLSQP",
                    bounds=[(0.0, 1.0)] * len(atoms),
                    constraints=[
                        dict(type="eq", fun=lambda w: w.sum() - 1, jac=lambda w: np.ones(len(w)))
                    ],
                    options=dict(ftol=1e-13, maxiter=500),
                )
                new = opt.x.clip(0, 1)
                new /= new.sum()
                if objective(new)[0] > objective(weights)[0] + 1e-10:
                    raise ArithmeticError("Hull correction increased the objective")
                weights = new
            g = weights @ np.array(growth)
            ek = sum(w * v for w, v in zip(weights, products) if w > 0)
            norm_cost = weights @ costs_array
            value = float(norm_cost + weights @ gram @ weights)
            offset = self.m * (2 * TAU / self.n * (g - self.reference) + 2 * KAPPA * (self.lap @ g))
            correction = ek * (2 * self.m / clones / self.budget[:, None])
            oracle, cert = self.oracle(cost, offset, correction, required_cost)
            ev = (self.aggregate @ oracle - self.target).tocoo()
            mv = sum(w * feature_dot(e, ek) for w, e in zip(weights, residual))
            gap = (
                norm_cost
                - feature_dot(oracle.tocoo(), cost) / self.m
                + 2 * (mv - feature_dot(ev, ek)) / clones
                + offset @ (g - row_mass(oracle)) / self.m
            )
            relative = (gap + cert) / (1 + abs(value))
            if gap < -5e-7 or (history and value > history[-1]["objective"] + 1e-8):
                raise ArithmeticError(f"Invalid objective/gap {value} {gap}")
            history.append(
                dict(iteration=it, objective=value, relative_gap=float(relative), oracle_gap=cert)
            )
            if it % 5 == 0:
                print(f"  FW {it}: objective={value:.7f} relative_gap={relative:.3g}", flush=True)
            if relative <= tolerance or it == updates:
                break
            add(oracle)
            weights = np.r_[weights, 0.0]
        result = sum(w * p for w, p in zip(weights, atoms) if w > 0).tocsr()
        g = row_mass(result)
        np.testing.assert_allclose(np.asarray(result.sum(0)), 1, atol=1e-8, rtol=0)
        np.testing.assert_allclose(
            np.bincount(self.group, weights=g)[1:], self.budget, rtol=0, atol=1e-8
        )
        if g.min() < 0:
            raise ValueError("Negative source mass")
        return result, history


def full_cost(frame, x, y):
    with torch.no_grad():
        sx = frame.S(x).numpy()
        row = np.sum((sx - x.numpy()) ** 2, axis=1) * (1 - float(frame.alpha)) / float(frame.alpha)
    cost = sx @ y.T
    cost *= -2
    cost += (np.sum(sx * sx, axis=1) + row)[:, None]
    cost += np.sum(y * y, axis=1)
    return cost


def fit_joint(seed, endpoints, prior, known, lap, kernel, library, out, settings, clone_lambda):
    """Alternate plan solves with updates of the invertible deformation."""
    x, y, b0, b6, norm = endpoints
    solver = Joint(b0, b6, prior, known, lap, kernel, library, clone_lambda=clone_lambda)
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(seed)
    source, target, weight = map(torch.from_numpy, build_clone_supervision(x, y, b0, b6))
    x = torch.from_numpy(x)
    yt = torch.from_numpy(y)
    A, b, _ = initialize_affine(x, yt, source, target, weight, 0.95, 0.03, 256)
    frame = COTFrame(x.shape[1], A=A, b=b)
    opt = torch.optim.Adam(frame.parameters(), lr=0.002)
    gen = torch.Generator().manual_seed(seed + 1000)
    bounds = torch.cat([x, yt, source, target])
    lo, hi = bounds.amin(0), bounds.amax(0)
    pad = 0.15 * (hi - lo).clamp_min(0.25)
    lo, hi = lo - pad, hi + pad
    quad = lambda: lo + torch.rand((24, x.shape[1]), generator=gen) * (hi - lo)
    audit_points = quad()

    def regularizer(points):
        return 8 * (
            weight * (frame.u(source) - (target - source)).square().sum(1)
        ).sum() + 0.003 * elastic_energy(frame, points)

    def update(bary=None, weights=None, old=None):
        opt.zero_grad(set_to_none=True)
        loss = regularizer(quad())
        if bary is not None:
            u = frame.u(x)
            loss += (
                0.95 * (weights * (u - (bary - x)).square().sum(1)).sum()
                + 0.01 * (u - old).square().sum(1).mean()
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(frame.parameters(), 10.0, error_if_nonfinite=True)
        opt.step()
        frame.project_()

    for _ in range(300):
        update()
    plan = None
    history = []
    audited = []
    checkpoint = out / "outer.pt"
    first = 0
    if checkpoint.exists():
        state = torch.load(checkpoint, weights_only=False)
        settings.check_resume(state)
        if state["static_beta"] != settings.beta_static:
            raise ValueError("Static beta differs from the checkpoint")
        if not state.get("align_lambda", True):
            raise ValueError("MMD weighting differs from the checkpoint")
        frame.load_state_dict(state["frame"])
        opt.load_state_dict(state["optimizer"])
        gen.set_state(state["rng"])
        plan = state["plan"]
        history = state["history"]
        first = len(history)
        audited = state.get("audited", [None] * first)
        if "pricing_support" in state:
            solver.support = state["pricing_support"]
            solver.old_prices = state["pricing_prices"]
    for outer in range(first, 7):
        print(f"Seed {seed} static {outer+1}/7", flush=True)
        cost = full_cost(frame, x, y)
        plan, record = solver.solve(cost, plan)
        del cost
        history.append(record)
        audited.append(record[-1]["objective"] + float(regularizer(audit_points).detach()))
        if outer < 6:
            g = row_mass(plan)
            totals = plan @ y
            bary = torch.from_numpy(
                np.divide(totals, g[:, None], out=np.zeros_like(totals), where=g[:, None] > 0)
            )
            previous = frame.u(x).detach()
            weights = torch.from_numpy(g / len(y))
            for _ in range(200):
                update(bary, weights, previous)
        tmp = checkpoint.with_suffix(".tmp")
        torch.save(
            dict(
                static_beta=settings.beta_static,
                settings=asdict(settings),
                frame=frame.state_dict(),
                optimizer=opt.state_dict(),
                rng=gen.get_state(),
                plan=plan,
                history=history,
                audited=audited,
                pricing_support=solver.support,
                pricing_prices=solver.old_prices,
            ),
            tmp,
        )
        tmp.replace(checkpoint)
    sparse.save_npz(out / "coupling.npz", plan)
    np.savez_compressed(out / "growth.npz", growth=row_mass(plan))
    torch.save(
        dict(state=frame.state_dict(), norm={**norm, "center": norm["center"].tolist()}),
        out / "frame.pt",
    )
    write_json(
        out / "static.json",
        dict(
            seed=seed,
            static_beta=settings.beta_static,
            settings=asdict(settings),
            mean_clone_lambda=float(solver.clone_lambda.mean()),
            rounds=history,
            audited_objective=audited,
            certificate=frame.audit(),
            nnz=plan.nnz,
            supervised=int(known.sum()),
        ),
    )
    print("static complete", flush=True)


class Fixed(Joint):
    """Keep each positive row mass fixed while refining its destination probabilities."""

    def __init__(self, a, b, p, kernel, weights, library):
        h = row_mass(p)
        super().__init__(
            a,
            b,
            h,
            np.isin(a, np.intersect1d(a[a >= 0], b)),
            sparse.csr_matrix((len(a), len(a))),
            kernel,
            library,
            clone_lambda=weights,
        )
        self.reference = h
        self.unit = 10**12
        units = p.copy()
        units.data = np.floor(units.data * self.unit).astype(np.int64)
        self.residual = p - units.astype(float) / self.unit
        self.fixed_supply = np.r_[row_mass(units), -np.asarray(units.sum(0)).ravel(), np.int64(0)]
        self.fixed_flags = np.zeros(self.n, dtype=np.int32)
        e = units.tocoo()
        self.start_keys = np.unique(e.row.astype(np.int64) * self.m + e.col)
        self.keys = self.start_keys
        self.f, self.g = np.zeros(self.n), np.zeros(self.m)

    def oracle(self, cost, offset, change, required_cost=None):
        # Row offsets are constant for every feasible plan.
        correction = np.vstack((np.zeros(self.m), change))
        keys = self.keys
        for _ in range(150):
            i, j = np.divmod(keys, self.m)
            costs = cost[i, j] + correction[self.group[i], j]
            flow = np.empty(len(keys))
            status = self.lib.restricted(
                self.n,
                self.m,
                len(keys),
                keys,
                costs,
                self.fixed_supply,
                self.fixed_flags,
                self.unit,
                flow,
                self.f,
                self.g,
            )
            if status:
                raise ArithmeticError(f"Infeasible restricted LP {status}")
            add = np.empty((self.n, 5), dtype=np.int32)
            self.lib.candidates(
                self.n, self.m, cost, correction, self.group, self.f, self.g, 5, 0, add
            )
            r, k = np.nonzero(add >= 0)
            if not len(r):
                break
            keys = np.union1d(keys, r.astype(np.int64) * self.m + add[r, k])
        else:
            raise ArithmeticError("Incomplete full graph pricing")
        use = flow > 0
        self.keys = np.union1d(self.start_keys, keys[use])
        atom = self.residual + sparse.csr_matrix((flow[use], (i[use], j[use])), shape=cost.shape)
        e = atom.tocoo()
        primal = e.data @ (cost[e.row, e.col] + correction[self.group[e.row], e.col])
        cert = (primal - self.reference @ self.f - self.g.sum()) / self.m + 2.1e-7
        if not 0 <= cert < 5e-7:
            raise ArithmeticError(f"Invalid pricing certificate {cert}")
        return atom, float(cert)


def refine(plan, frame, endpoints, kernel, library, weights):
    """Resolve P at fixed S and G with at most 30 fully corrective updates."""
    x, y, left, right, _ = endpoints
    growth = row_mass(plan)
    keep = np.flatnonzero(growth > 0)
    ids = np.intersect1d(left[left >= 0], right)
    np.testing.assert_array_equal(ids, np.intersect1d(left[keep][left[keep] >= 0], right))
    cost = np.ascontiguousarray(full_cost(frame, torch.from_numpy(x[keep]), y))
    start = plan[keep]
    solver = Fixed(left[keep], right, start, kernel, weights, library)
    result, history = solver.solve(cost, start, updates=30, tolerance=1e-5)
    geom, _, e, ek = solver.parts(result, cost)
    penalty = feature_dot(e, ek) / len(ids)
    np.testing.assert_allclose(geom + penalty, history[-1]["objective"], rtol=0, atol=1e-9)
    edges = result.tocoo()
    final = sparse.csr_matrix((edges.data, (keep[edges.row], edges.col)), shape=plan.shape)
    final.eliminate_zeros()
    np.testing.assert_allclose(row_mass(final), growth, atol=1e-8, rtol=0)
    return final, dict(transport=geom, mmd=penalty, mean_lambda=weights.mean(), iterations=history)
