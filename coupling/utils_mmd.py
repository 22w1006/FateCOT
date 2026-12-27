"""MMD kernels and balanced COT-MMD for the motion of zero-growth sources."""

import ctypes
import time

import numpy as np
import torch
from numpy.ctypeslib import ndpointer
from scipy import sparse
from scipy.optimize import minimize
from scipy.spatial.distance import cdist, pdist

from .utils_ot import (
    compute_cot_plans,
    coupled_cost,
    marginal_error,
    normalize_snapshots,
    solve_balanced_ot,
)


def gaussian_kernel(target, scales, block_size=256):
    """计算多个带宽的高斯核均值，分行计算以减少临时内存。"""
    kernel = np.empty((len(target), len(target)), dtype=np.float64)
    for start in range(0, len(target), block_size):
        # 本批每一行都与全部 m 个目标比较；distances/block 为 [本批行数,m]。
        distances = cdist(target[start : start + block_size], target, "sqeuclidean")
        block = np.zeros_like(distances)
        for scale in scales:
            block += np.exp(-distances / (2 * scale**2))
        kernel[start : start + block_size] = block / len(scales)
    return kernel


@torch.no_grad()
def transport_cost(frame, x, y, block_size=256):
    """计算固定形变下的完整 COT 配对代价，分行写入 NumPy 矩阵。"""
    cost = np.empty((len(x), len(y)), dtype=np.float64)
    target = torch.as_tensor(y, device=frame.A.device, dtype=frame.A.dtype)
    for start in range(0, len(x), block_size):
        source = torch.as_tensor(
            x[start : start + block_size], device=frame.A.device, dtype=frame.A.dtype
        )
        cost[start : start + block_size] = (
            coupled_cost(frame, source, target).double().cpu().numpy()
        )
    return cost


class CloneMMD:
    """构造各 clone 的后代概率，计算 clone 等权的 MMD² 及计划梯度。

    I_c/J_c 是 clone c 的源/目标细胞索引，A_c = |I_c|/n 为其源概率质量。
    B[c,i] = 1(i∈I_c)/A_c，Q[c,j] = 1(j∈J_c)/|J_c|。
    对联合计划 π[n,m]，P = B @ π 得到每个 clone 的预测后代概率 [C,m]。
    P、Q 每行和为 1；M(π) = (1/C) Σ_c (P[c]-Q[c]) K (P[c]-Q[c]).T。
    """

    def __init__(self, target, barcode0, barcode1, seed=2027, bandwidth=None):
        """建立 clone 汇总矩阵、实测后代概率和三尺度高斯核。"""
        self.clones = np.intersect1d(barcode0[barcode0 >= 0], barcode1[barcode1 >= 0])
        if not len(self.clones):
            raise ValueError("CloneMMD 需要至少一个可见共享 clone。")
        self.rows = [np.flatnonzero(barcode0 == c) for c in self.clones]
        self.mass = np.array([len(rows) / len(barcode0) for rows in self.rows])
        rr = np.concatenate([np.full(len(rows), k) for k, rows in enumerate(self.rows)])
        cc = np.concatenate(self.rows)
        # π 已包含源质量 1/n；B 除以 A_c，将 clone 发出的联合质量变成条件概率。
        values = np.concatenate(
            [np.full(len(rows), 1 / mass) for rows, mass in zip(self.rows, self.mass)]
        )
        self.aggregate = sparse.csr_matrix(
            (values, (rr, cc)), shape=(len(self.clones), len(barcode0))
        )
        self.target = np.zeros((len(self.clones), len(target)))
        for k, clone in enumerate(self.clones):
            selected = barcode1 == clone
            self.target[k, selected] = 1 / selected.sum()
        if bandwidth is None:
            selected = np.random.default_rng(seed).choice(
                len(target), min(1024, len(target)), replace=False
            )
            distances = pdist(target[selected])
            positive = distances[distances > 0]
            if not len(positive):
                raise ValueError("目标点没有正距离，请显式设置正的 bandwidth。")
            bandwidth = float(np.median(positive))
        self.bandwidth = float(bandwidth)
        if not np.isfinite(self.bandwidth) or self.bandwidth <= 0:
            raise ValueError("bandwidth 必须为有限正数。")
        self.scales = self.bandwidth * np.array([0.5, 1.0, 2.0])
        self.kernel = gaussian_kernel(target, self.scales)

    def residual(self, plan):
        """计算各 clone 的预测与实测后代概率之差 E = B @ π - Q。"""
        probability = self.aggregate @ plan
        if sparse.issparse(probability):
            probability = probability.toarray()
        return np.asarray(probability) - self.target

    def value(self, plan):
        """计算 clone 等权的经验 MMD²，包含核矩阵对角项。"""
        residual = self.residual(plan)
        return float(np.sum((residual @ self.kernel) * residual) / len(self.clones))

    def add_gradient(self, cost, kernel_residual, strength):
        """将 λM(π) 对计划的梯度原地加到代价矩阵上。"""
        for k, rows in enumerate(self.rows):
            cost[rows] += 2 * strength * kernel_residual[k] / (len(self.clones) * self.mass[k])


def sparse_dot(plan, cost):
    """只遍历计划的非零项，计算运输代价 <π,D> = Σ_ij π[i,j]D[i,j]。"""
    coo = plan.tocoo(copy=False)
    return float(coo.data @ cost[coo.row, coo.col])


class DistributionOT:
    """在固定代价与固定核下，用完全校正 Frank–Wolfe 优化平衡计划。

    F(π) = <π,D> + λM(π)，π∈Π(1/n,1/m)。
    保存 R 张候选计划 V_r[n,m]，以 π = Σ_r w_r V_r 表示当前计划。
    权重满足 w>=0、Σ_r w_r=1；每次加入新候选后重新优化全部权重。
    """

    def __init__(
        self, supervision, strength, ot_max_iter=10_000_000, ot_threads=1, linear_solver=None
    ):
        """初始化固定 S 的计划求解器及候选计划缓存。"""
        self.supervision, self.strength, self.ot_max_iter = supervision, strength, ot_max_iter
        self.linear_solver = linear_solver or self.linear_ot
        self.ot_threads = ot_threads
        self.atoms, self.residuals, self.kernel_residuals = [], [], []
        self.gram = np.empty((0, 0))
        self.weights = np.empty(0)

    def linear_ot(self, cost):
        """求解全量、无熵的线性平衡 OT 子问题。"""
        import ot

        a = np.full(cost.shape[0], 1 / cost.shape[0])
        b = np.full(cost.shape[1], 1 / cost.shape[1])
        plan, log = ot.emd(
            a,
            b,
            np.ascontiguousarray(cost),
            log=True,
            numItermax=self.ot_max_iter,
            numThreads=self.ot_threads,
        )
        if log.get("warning"):
            raise RuntimeError(log["warning"])
        if marginal_error(plan, a, b) > 1e-8:
            raise RuntimeError("线性子问题未满足概率边缘。")
        return plan

    def add_atom(self, plan):
        """加入一张可行候选计划，缓存它的残差及与旧候选的 MMD 交叉项。"""
        residual = self.supervision.residual(plan)
        kernel_residual = residual @ self.supervision.kernel
        cross = [float(np.sum(r * kernel_residual) / len(residual)) for r in self.residuals]
        gram = np.empty((len(cross) + 1, len(cross) + 1))
        gram[:-1, :-1] = self.gram
        gram[-1, :-1] = gram[:-1, -1] = cross
        gram[-1, -1] = np.sum(residual * kernel_residual) / len(residual)
        self.gram = gram
        self.atoms.append(plan)
        self.residuals.append(residual)
        self.kernel_residuals.append(kernel_residual)
        self.weights = np.r_[self.weights, 0.0] if len(self.weights) else np.ones(1)

    def correct_weights(self, costs):
        """固定候选计划，在概率单纯形上重新优化全部混合权重。"""

        def objective(w):
            """返回权重二次目标及解析梯度，供 SLSQP 调用。"""
            product = self.gram @ w
            return (
                float(costs @ w + self.strength * (w @ product)),
                costs + 2 * self.strength * product,
            )

        previous = objective(self.weights)[0]
        result = minimize(
            objective,
            self.weights,
            jac=True,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * len(costs),
            constraints={
                "type": "eq",
                "fun": lambda w: w.sum() - 1,
                "jac": lambda w: np.ones_like(w),
            },
            options={"ftol": 1e-12, "maxiter": 2000},
        )
        if not result.success:
            raise RuntimeError(f"计划混合权重优化失败：{result.message}")
        weights = np.maximum(result.x, 0.0)
        weights /= weights.sum()
        # 从梯度大的非零权重 source 向梯度最小的 target 转移质量 η。
        # f(w+η(e_target-e_source)) = f(w)-η*gap+0.5*η²*curvature。
        # 最优可行步长为 min(w[source], gap/curvature)，零曲率时转移全部可用质量。
        for _ in range(10000):
            gradient = costs + 2 * self.strength * (self.gram @ weights)
            target = int(gradient.argmin())
            active = np.flatnonzero(weights > 0)
            source = int(active[np.argmax(gradient[active])])
            gap = gradient[source] - gradient[target]
            if gap <= 1e-11 * (1 + np.max(abs(gradient))):
                break
            curvature = (
                2
                * self.strength
                * (
                    self.gram[source, source]
                    + self.gram[target, target]
                    - 2 * self.gram[source, target]
                )
            )
            step = min(weights[source], gap / curvature) if curvature > 1e-15 else weights[source]
            weights[source] -= step
            weights[target] += step
        if objective(weights)[0] > previous + 1e-8 * (1 + abs(previous)):
            raise RuntimeError("完全校正步骤增加了目标函数。")
        self.weights = weights

    def plan(self):
        """根据当前权重合成 π = Σ_r w_r V_r。"""
        return sum(w * plan for w, plan in zip(self.weights, self.atoms) if w > 0).tocsr()

    def solve(self, cost, max_updates=30, tolerance=1e-5):
        """迭代加入线性 OT 候选并完全校正权重，最小化固定 S 的目标 F。"""
        if max_updates < 0 or tolerance < 0 or self.strength < 0:
            raise ValueError("MMD 权重、更新预算和容差需要非负。")
        if not self.atoms:
            initial = self.linear_solver(cost)
            self.add_atom(sparse.csr_matrix(initial))
            del initial
        costs = np.array([sparse_dot(plan, cost) for plan in self.atoms])
        self.correct_weights(costs)
        history = []
        for iteration in range(max_updates + 1):
            start = time.perf_counter()
            kr = sum(w * r for w, r in zip(self.weights, self.kernel_residuals))
            # kr[C,m] = E(π)@K；gram 将全体 clone 的 MMD 压缩为 R×R 二次型。
            mmd = float(self.weights @ self.gram @ self.weights)
            transport = float(costs @ self.weights)
            objective = transport + self.strength * mmd
            linearized = cost.copy()
            self.supervision.add_gradient(linearized, kr, self.strength)
            atom = sparse.csr_matrix(self.linear_solver(linearized))
            del linearized
            atom_cost = sparse_dot(atom, cost)
            atom_residual = self.supervision.residual(atom)
            mean_residual = sum(w * r for w, r in zip(self.weights, self.residuals))
            gap = (
                transport
                - atom_cost
                + 2 * self.strength * float(np.sum((mean_residual - atom_residual) * kr) / len(kr))
            )
            relative_gap = max(0.0, gap) / (1 + abs(objective))
            if gap < -1e-7 * (1 + abs(objective)):
                raise RuntimeError(f"FW 最优性间隙为异常负值：{gap}")
            row = dict(
                iteration=iteration,
                transport=transport,
                mmd=mmd,
                objective=objective,
                gap=gap,
                relative_gap=relative_gap,
                atoms=len(self.atoms),
                seconds=time.perf_counter() - start,
            )
            history.append(row)
            print(
                f"  FW {iteration:02d}: transport={transport:.6f} MMD={mmd:.6f} "
                f"gap={gap:.3e} relative={relative_gap:.3e}",
                flush=True,
            )
            # 最后一轮只认证当前计划；返回的 gap 始终对应返回的计划。
            if relative_gap <= tolerance or iteration == max_updates:
                break
            self.add_atom(atom)
            costs = np.r_[costs, atom_cost]
            self.correct_weights(costs)
        plan = self.plan()
        error = marginal_error(plan, 1 / cost.shape[0], 1 / cost.shape[1])
        if error > 1e-8:
            raise RuntimeError(f"混合计划边缘误差：{error}")
        return plan, dict(
            history=history,
            converged=relative_gap <= tolerance,
            relative_gap=relative_gap,
            gap=gap,
            marginal_error=error,
            updates=iteration,
            stop_reason="tolerance" if relative_gap <= tolerance else "update_budget",
        )


@torch.no_grad()
def refine_cot_plans(
    X,
    barcode,
    plans,
    frames,
    *,
    strength=1.0,
    max_updates=30,
    tolerance=1e-5,
    bandwidth=None,
    seed=2027,
    ot_max_iter=10_000_000,
    ot_threads=1,
    max_plan_entries=9_000_000,
    linear_solver=None,
):
    """以原 COT 计划为初值，固定各区间的 S，追加 MMD coupling 后优化。"""
    if not len(plans) == len(frames) == len(X) - 1 or len(barcode) != len(X):
        raise ValueError("每个相邻快照区间需要一张计划和一个形变。")
    if strength < 0 or max_updates < 0 or tolerance < 0:
        raise ValueError("MMD 权重、更新预算和容差需要非负。")
    result, diagnostics = [], []
    for k, (plan, frame) in enumerate(zip(plans, frames)):
        started = time.perf_counter()
        x, y = [np.asarray(a, dtype=np.float64) for a in X[k : k + 2]]
        b0, b1 = [np.asarray(a) for a in barcode[k : k + 2]]
        clones = np.intersect1d(b0[b0 >= 0], b1[b1 >= 0])
        active = strength > 0 and len(clones) > 0
        if len(x) * len(y) > max_plan_entries or (active and len(y) ** 2 > max_plan_entries):
            raise ValueError("全量计划或 MMD 核超过 max_plan_entries。")
        plan = np.asarray(plan, dtype=np.float64)
        if plan.shape != (len(x), len(y)) or not np.isfinite(plan).all() or np.any(plan < 0):
            raise ValueError("初始计划需要与端点对应且包含有限非负质量。")
        error = marginal_error(plan, 1 / len(x), 1 / len(y))
        if error > 1e-8:
            raise ValueError("初始计划不满足均匀概率边缘。")
        before = {name: value.clone() for name, value in frame.state_dict().items()}
        cost = transport_cost(frame, x, y)
        transport = float(np.einsum("ij,ij->", plan, cost))
        record = dict(
            interval=k,
            n_clones=len(clones),
            shape=list(plan.shape),
            strength=strength,
            transport_before=transport,
            transport_after=transport,
            mmd_before=None,
            mmd_after=None,
            objective_before=transport,
            objective_after=transport,
            marginal_error=error,
            updates=0,
            converged=None,
            relative_gap=None,
            gap=None,
            bandwidth=None,
            history=[],
        )
        if active:
            supervision = CloneMMD(y, b0, b1, seed=seed + k, bandwidth=bandwidth)
            solver = DistributionOT(supervision, strength, ot_max_iter, ot_threads, linear_solver)
            solver.add_atom(sparse.csr_matrix(plan))
            initial_mmd = supervision.value(plan)
            refined, info = solver.solve(cost, max_updates, tolerance)
            final_mmd = supervision.value(refined)
            final_transport = sparse_dot(refined, cost)
            record.update(
                info,
                bandwidth=supervision.bandwidth,
                mmd_before=initial_mmd,
                mmd_after=final_mmd,
                objective_before=transport + strength * initial_mmd,
                objective_after=final_transport + strength * final_mmd,
                transport_after=final_transport,
            )
            if record["objective_after"] > record["objective_before"] + 1e-8 * (
                1 + abs(record["objective_before"])
            ):
                raise RuntimeError("MMD 后处理增加了完整目标。")
            refined = refined.toarray()
        else:
            refined = plan.copy()
            record["stop_reason"] = "disabled" if strength == 0 else "no_shared_clones"
        unchanged = all(
            torch.equal(value, before[name]) for name, value in frame.state_dict().items()
        )
        if not unchanged or not np.isfinite(refined).all() or np.any(refined < 0):
            raise RuntimeError("MMD 后处理改变了形变或产生异常质量。")
        record.update(frame_unchanged=unchanged, seconds=time.perf_counter() - started)
        result.append(refined)
        diagnostics.append(record)
    return result, diagnostics


class BalancedTransport:
    """Reuse feasible edges between linear subproblems with the same uniform marginals."""

    def __init__(self, library, n, m):
        self.library = ctypes.CDLL(str(library))
        f64 = ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        i32 = ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
        i64 = ndpointer(dtype=np.int64, flags="C_CONTIGUOUS")
        c_int = ctypes.c_int
        self.library.price.argtypes = [c_int, c_int, f64, f64, f64, c_int, i32, ctypes.c_bool]
        self.library.price.restype = ctypes.c_double
        self.library.restricted_ot.argtypes = [c_int, c_int, c_int, i64, f64, f64, f64, f64]
        # The uniform quantile coupling is a feasible starting support built only from n and m.
        bounds = np.union1d(np.arange(n, dtype=np.int64) * m, np.arange(m, dtype=np.int64) * n)
        self.keys = (bounds // m) * m + bounds // n
        self.f = np.zeros(n)
        self.g = np.zeros(m)
        self.certificates = []

    def solve(self, cost):
        """Return the sparse plan once all omitted edges satisfy the dual bound."""
        n, m = len(self.f), len(self.g)
        cost = np.ascontiguousarray(cost, dtype=np.float64)
        if cost.shape != (n, m):
            raise ValueError("Balanced cost matrix must match the endpoint sizes")
        columns = np.empty((n, 8), dtype=np.int32)
        keys = self.keys
        mass = None  # Populated by the first restricted solve before testing its dual gap.
        for iteration in range(80):
            slack = self.library.price(
                n, m, cost, self.f, self.g, columns.shape[1], columns, iteration == 0
            )
            if mass is not None and slack >= -1e-9:
                keep = mass > 0
                support = keys[keep]
                plan = sparse.csr_matrix(
                    (mass[keep], (support // m, support % m)), shape=cost.shape
                )
                value = mass[keep] @ cost.ravel()[support]
                # Lowering all source potentials by the worst violation gives a feasible dual.
                gap = value - (self.f.mean() + self.g.mean() + min(0.0, slack))
                error = max(
                    abs(np.asarray(plan.sum(1)) - 1 / n).max(),
                    abs(np.asarray(plan.sum(0)) - 1 / m).max(),
                )
                if not (-1e-9 <= gap <= 3e-9 and error < 1e-12):
                    raise ArithmeticError(
                        f"Invalid balanced OT certificate: gap={gap}, marginal error={error}"
                    )
                self.certificates.append(
                    dict(gap=float(gap), marginal_error=float(error), rounds=iteration)
                )
                self.keys = support
                return plan
            i, k = np.nonzero(columns >= 0)
            keys = np.union1d(keys, i.astype(np.int64) * m + columns[i, k])
            mass = np.empty(len(keys))
            if self.library.restricted_ot(n, m, len(keys), keys, cost, mass, self.f, self.g):
                raise ArithmeticError("Infeasible balanced transport subproblem")
        raise ArithmeticError("Full-matrix balanced OT pricing did not converge")

    def dense(self, cost, **_):
        """The deformation update uses the plan for a dense barycentric projection."""
        return self.solve(cost).toarray()


MAX_ENTRIES = 350_000_000


def fit_coupling(
    snapshots, barcodes, days=(2, 6), *, seed=17, max_entries=MAX_ENTRIES, library=None
):
    """Fit on the two training endpoints. Return CSR plan, frozen frame, transform and diagnostics."""
    days = np.asarray(days, dtype=np.float64)
    if (
        len(snapshots) != 2
        or len(barcodes) != 2
        or days.shape != (2,)
        or not np.isfinite(days).all()
        or days[0] >= days[1]
    ):
        raise ValueError("Provide two snapshots, two barcode arrays and increasing endpoint times")
    points = [np.asarray(x, dtype=np.float64) for x in snapshots]
    labels = [np.asarray(b) for b in barcodes]
    for x, b in zip(points, labels):
        if x.ndim != 2 or min(x.shape) == 0 or not np.isfinite(x).all():
            raise ValueError("Each endpoint must be a nonempty finite matrix")
        if b.shape != (len(x),) or not np.issubdtype(b.dtype, np.integer) or (b < -1).any():
            raise ValueError("Provide one integer clone ID per cell, with -1 for unknown")
    if points[0].shape[1] != points[1].shape[1]:
        raise ValueError("Endpoint coordinates must use the same feature space")
    if seed < 0:
        raise ValueError("seed must be nonnegative")
    shared = np.intersect1d(labels[0][labels[0] >= 0], labels[1][labels[1] >= 0])
    if not shared.size:
        raise ValueError("COT-MMD requires at least one clone observed at both endpoints")
    if max(len(points[0]) * len(points[1]), len(points[1]) ** 2) > max_entries:
        raise ValueError("Transport or target kernel exceeds max_entries")

    x, times, norm = normalize_snapshots(points, days)
    oracle = BalancedTransport(library, len(x[0]), len(x[1])) if library is not None else None
    plans, frames, action = compute_cot_plans(
        x,
        times,
        barcode=labels,
        seed=seed,
        max_plan_entries=max_entries,
        ot_max_iter=10_000_000,
        progress=False,
        global_ot=oracle.dense if oracle else solve_balanced_ot,
    )
    refined, mmd = refine_cot_plans(
        x,
        labels,
        plans,
        frames,
        strength=1.0,
        linear_solver=oracle.solve if oracle else None,
        max_updates=30,
        tolerance=1e-5,
        seed=2027,
        ot_threads=2,
        max_plan_entries=max_entries,
    )
    return (
        sparse.csr_matrix(refined[0]),
        frames[0],
        norm,
        dict(
            seed=seed,
            static_action=action,
            static=frames[0].static_info,
            mmd=mmd[0],
            ot_certificates=oracle.certificates if oracle else [],
        ),
    )
