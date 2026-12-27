"""OT primitives, invertible COT frames and clone-supervised deformation fitting."""

import math
import warnings

import numpy as np
import torch
from torch import nn
from torch.func import functional_call, jacrev, vmap
from tqdm import tqdm


def as_numpy(x, dtype=np.float64):
    """将数组或 Tensor 转为 NumPy 数组。"""
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=dtype)


def probabilities(w, n):
    """将权重归一化为概率。"""
    w = np.ones(n) if w is None else as_numpy(w)
    return w / w.sum()


def normalize_snapshots(X, t_train, time_span=None):
    """用训练快照的公共中心和标量 RMS 统一空间，并归一化时间。"""
    arrays, times = [as_numpy(x) for x in X], as_numpy(t_train)
    points = np.concatenate(arrays)
    center = points.mean(0)
    scale = float(np.sqrt(np.mean((points - center) ** 2)))
    if scale < 1e-12:
        scale = 1.0
    span = np.asarray(time_span if time_span is not None else times[[0, -1]], dtype=float)
    normalizer = dict(
        center=center, scale=scale, time_origin=float(span[0]), time_scale=float(span[1] - span[0])
    )
    return (
        [(x - center) / scale for x in arrays],
        (times - span[0]) / (span[1] - span[0]),
        normalizer,
    )


def solve_balanced_ot(cost, a=None, b=None, numItermax=1_000_000):
    """求解无熵正则的精确平衡 OT。"""
    import ot as pot

    cost = np.ascontiguousarray(as_numpy(cost))
    a = probabilities(a, cost.shape[0])
    b = probabilities(b, cost.shape[1])
    plan, log = pot.emd(a, b, cost, numItermax=numItermax, log=True)
    if log.get("warning"):
        raise RuntimeError(f'精确 OT 未正常完成：{log["warning"]}')
    if marginal_error(plan, a, b) > 1e-7:
        raise RuntimeError("OT 计划未满足给定的概率边缘。")
    return plan


def marginal_error(plan, a, b):
    """计算运输计划的最大边缘误差。"""
    return float(max(np.abs(plan.sum(1) - a).max(), np.abs(plan.sum(0) - b).max()))


def build_clone_supervision(
    x0, x1, barcode0, barcode1, min_cells=1, max_plan_entries=4_000_000, return_info=False
):
    """通过克隆内 OT，为每个源细胞构造目标质心和监督权重。"""
    import ot as pot

    x0, x1 = as_numpy(x0), as_numpy(x1)
    b0, b1 = as_numpy(barcode0, dtype=None), as_numpy(barcode1, dtype=None)
    clones = [
        c
        for c in np.intersect1d(b0, b1)
        if c >= 0 and np.sum(b0 == c) >= min_cells and np.sum(b1 == c) >= min_cells
    ]
    sources, targets, weights = [], [], []
    for clone in clones:
        xx, yy = x0[b0 == clone], x1[b1 == clone]
        if len(xx) * len(yy) > max_plan_entries:
            raise ValueError(f"clone {clone} 的稠密 OT 超过 max_plan_entries。")
        Q = solve_balanced_ot(pot.dist(xx, yy, metric="sqeuclidean"))
        # Q 的行和为 1/n_c；除以它得到每个源细胞的目标条件分布。
        target = Q @ yy * len(xx)
        sources.append(xx)
        targets.append(target)
        weights.append(np.full(len(xx), 1.0 / (len(clones) * len(xx))))
    d = x0.shape[1]
    result = (
        (np.concatenate(sources), np.concatenate(targets), np.concatenate(weights))
        if clones
        else (np.empty((0, d)), np.empty((0, d)), np.empty(0))
    )
    if return_info:
        return (
            *result,
            dict(
                clone_ids=[int(c) for c in clones], n_clones=len(clones), n_landmarks=len(result[0])
            ),
        )
    return result


@torch.no_grad()
def affine_certificate(A, intervals=256):
    """估计 sI+(1-s)A 在 s∈[0,1] 上的最小奇异值下界，含网格修正。"""
    A = A.detach().double().cpu()
    eye = torch.eye(len(A), dtype=A.dtype)
    lip = float(torch.linalg.matrix_norm(eye - A, ord=2))
    grid_min = float("inf")
    for ts in torch.linspace(0, 1, intervals + 1, dtype=A.dtype).split(32):
        B = ts[:, None, None] * eye + (1 - ts[:, None, None]) * A
        grid_min = min(grid_min, float(torch.linalg.svdvals(B)[:, -1].min()))
    safety = 1e-6 * (1 + float(torch.linalg.matrix_norm(A, ord=2)))
    return grid_min - lip / (2 * intervals) - safety


def coupled_cost(frame, x0, x1):
    """计算包含位移常数项的完整 COT 混合平方代价。"""
    return (1 - frame.alpha) * torch.cdist(x0, x1).square() + frame.alpha * torch.cdist(
        x0 + frame.u(x0), x1
    ).square()


def elastic_energy(frame, points):
    """计算线性化弹性能 0.5*E[||sym(Du)||_F²+tr(Du)²]。"""
    J = vmap(jacrev(lambda x: frame.u(x[None, :])[0]))(points)
    strain = 0.5 * (J + J.transpose(-1, -2))
    divergence = J.diagonal(dim1=-2, dim2=-1).sum(-1)
    return 0.5 * (strain.square().sum((-1, -2)) + divergence.square()).mean()


@torch.no_grad()
def initialize_affine(x0, x1, lm0, lm1, weights, alpha, ridge, intervals):
    """用加权 ridge 拟合 S，并向恒等矩阵收缩至可逆。"""
    dim = x0.shape[1]
    eye = torch.eye(dim, device=x0.device, dtype=x0.dtype)
    if len(lm0):
        target = lm0 + alpha * (lm1 - lm0)
        w = weights[:, None]
        xm, ym = (w * lm0).sum(0), (w * target).sum(0)
        xc, yc = lm0 - xm, target - ym
        gram = xc.T @ (w * xc)
        reg = ridge * max(float(torch.trace(gram)) / dim, 1e-3)
        delta = torch.linalg.solve(gram + reg * eye, xc.T @ (w * (yc - xc)))
        raw_A = (eye + delta).T
    else:
        raw_A = eye.clone()
        xm = x0.mean(0)
        ym = xm + alpha * (x1.mean(0) - xm)
    shrink = 1.0
    for _ in range(30):
        A = eye + shrink * (raw_A - eye)
        if affine_certificate(A, intervals) >= 0.35:
            return A, ym - A @ xm, shrink
        shrink *= 0.5
    raise RuntimeError("仿射初始化收缩后仍无法认证。")


def row_mass(plan):
    return np.asarray(plan.sum(axis=1)).ravel()


def column_mass(plan):
    return np.asarray(plan.sum(axis=0)).ravel()


def _time_column(t, x):
    """将时间广播为逐样本的列向量。"""
    t = torch.as_tensor(t, dtype=x.dtype, device=x.device).reshape(-1, 1)
    return t.expand(len(x), 1)


class _SpectralMLP(nn.Module):
    """各线性层显式投影谱范数的光滑残差分支；输出层初始为零。"""

    def __init__(self, dim, width, depth, linear_only=False, init_dtype=None):
        """初始化可做谱范数投影的残差分支，输出层初始为零。"""
        super().__init__()
        sizes = [dim, dim] if linear_only else [dim] + [width] * depth + [dim]
        self.layers = nn.ModuleList(
            nn.Linear(a, b, dtype=init_dtype) for a, b in zip(sizes[:-1], sizes[1:])
        )
        for layer in self.layers[:-1]:
            nn.init.orthogonal_(layer.weight)
            nn.init.zeros_(layer.bias)
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, x):
        """计算残差分支的输出。"""
        for layer in self.layers[:-1]:
            x = torch.tanh(layer(x))
        return self.layers[-1](x)

    @torch.no_grad()
    def project_(self, cap=0.9999):
        """截断各层权重的奇异值，限制分支的 Lipschitz 常数。"""
        for layer in self.layers:
            U, s, Vh = torch.linalg.svd(layer.weight, full_matrices=False)
            if float(s.max()) > cap:
                layer.weight.copy_((U * s.clamp_max(cap)[None, :]) @ Vh)

    @torch.no_grad()
    def lipschitz_bound(self):
        """用各层谱范数乘积计算分支的 Lipschitz 上界。"""
        return math.prod(
            float(torch.linalg.matrix_norm(layer.weight.double(), ord=2)) for layer in self.layers
        )


class COTFrame(nn.Module):
    """单个时间区间的静态形变 S(x)=Ax+b+g(x)，u=(S-x)/alpha。

    A 冻结；b 与 g 可训练。g 是一条线性分支和一条 tanh 分支的凸组合，
    其 Lipschitz 预算为 kappa*m_A，保证 Phi_s=s*Id+(1-s)*S 全程可逆。
    点云按行存储，所以 Ax 在代码中写作 x @ A.T。
    """

    def __init__(
        self,
        dim,
        alpha=0.95,
        width=48,
        depth=2,
        kappa=0.65,
        A=None,
        b=None,
        certificate_intervals=256,
        inverse_atol=2e-6,
        inverse_rtol=2e-6,
        inverse_max_iter=160,
        branch_init_dtype=None,
    ):
        """初始化单区间的可逆形变 S(x)=Ax+b+g(x)。"""
        super().__init__()
        if not 0 < alpha < 1 or not 0 < kappa < 1:
            raise ValueError("需要 0<alpha<1 和 0<kappa<1。")
        A = torch.eye(dim) if A is None else torch.as_tensor(A).detach().clone()
        b = A.new_zeros(dim) if b is None else torch.as_tensor(b, device=A.device, dtype=A.dtype)
        margin = affine_certificate(A, certificate_intervals)
        if not margin > 0:
            raise ValueError("A 到 I 的插值缺少正奇异值下界，不能保证全程可逆。")
        self.dim = dim
        self.register_buffer("alpha", A.new_tensor(alpha))
        self.register_buffer("A", A)
        self.register_buffer("m_A", A.new_tensor(margin))
        self.register_buffer("budget", A.new_tensor(kappa * margin))
        self.translation = nn.Parameter(b.clone())
        self.branches = nn.ModuleList(
            [
                _SpectralMLP(dim, width, depth, linear_only=True, init_dtype=branch_init_dtype),
                _SpectralMLP(dim, width, depth, init_dtype=branch_init_dtype),
            ]
        ).to(A)
        self.logits = nn.Parameter(A.new_zeros(2))
        self.certificate_intervals = certificate_intervals
        self.inverse_atol, self.inverse_rtol = inverse_atol, inverse_rtol
        self.inverse_max_iter = inverse_max_iter
        self.history = []
        self.static_info = {}
        self.project_()

    def residual(self, x):
        """用残差分支的凸组合计算 g(x)，其 Lipschitz 上界受 budget 限制。"""
        p = self.logits.softmax(0)
        return self.budget * sum(p[k] * branch(x) for k, branch in enumerate(self.branches))

    def S(self, x):
        """计算部分形变 S(x)=Ax+b+g(x)=x+alpha*u(x)。"""
        return x @ self.A.T + self.translation + self.residual(x)

    def forward(self, x):
        """提供 frame(x) 调用入口，等同于 S(x)。"""
        return self.S(x)

    def u(self, x):
        """计算完整静态位移 u(x)=(S(x)-x)/alpha。"""
        return (self.S(x) - x) / self.alpha

    def phi(self, t, x):
        """计算随时间变化的坐标变换 Phi_t(x)=t*x+(1-t)*S(x)。"""
        t = _time_column(t, x)
        return t * x + (1 - t) * self.S(x)

    def dt_phi(self, t, x):
        """计算固定位置下的时间偏导 d_t Phi_t(x)=x-S(x)。"""
        return x - self.S(x)

    @torch.no_grad()
    def project_(self):
        """投影所有残差分支，维持 Lipschitz 约束。"""
        for branch in self.branches:
            branch.project_()

    @torch.no_grad()
    def audit(self):
        """检查实际参数是否满足可逆性约束，适用于训练、类型转换或加载后。"""
        margin = affine_certificate(self.A, self.certificate_intervals)
        p = self.logits.softmax(0).double().cpu().numpy()
        lip = float(self.budget) * sum(
            float(w) * branch.lipschitz_bound() for w, branch in zip(p, self.branches)
        )
        # inverse 用 budget 估计位置误差，所以实际范数和预算都需满足这个下界。
        if not (float(self.budget) < margin and lip <= float(self.budget) * (1 + 1e-5)):
            raise RuntimeError("形变未通过可逆性检查；确认每次静态更新后执行 project_。")
        self.m_A.fill_(margin)
        return dict(
            m_A=margin,
            residual_lipschitz_bound=lip,
            residual_budget=float(self.budget),
            lower_bound=margin - float(self.budget),
        )

    @torch.no_grad()
    def inverse(self, t, z, max_iter=None):
        """用 float64 压缩迭代求 Phi_t 的逆，不构建反向图。"""
        t = _time_column(t, z)
        output_dtype = z.dtype
        z, t = z.double(), t.double()
        A, translation = self.A.double(), self.translation.double()
        if self.A.dtype == torch.float64:
            evaluate_S = self.S
        else:
            # 临时的双精度参数视图；不把整个模型转 double，也不破坏已注册的 Parameter。
            state64 = {
                name: value.double()
                for name, value in [*self.named_parameters(), *self.named_buffers()]
            }

            def evaluate_S(x):
                """用当前参数的 float64 视图计算 S(x)，减少求逆的舍入误差。"""
                return functional_call(self, state64, (x,))

        limit = self.inverse_max_iter if max_iter is None else max_iter
        eye = torch.eye(self.dim, device=z.device, dtype=z.dtype)
        B = t[:, :, None] * eye + (1 - t[:, :, None]) * A
        LU, pivots = torch.linalg.lu_factor(B)
        rhs = z - (1 - t) * translation
        lower = (self.m_A.double() - (1 - t) * self.budget.double()).squeeze(-1)
        x = torch.linalg.lu_solve(LU, pivots, rhs.unsqueeze(-1)).squeeze(-1)
        tolerance = self.inverse_atol + self.inverse_rtol * z.norm(dim=-1)
        for step in range(limit + 1):
            sx = evaluate_S(x)
            gx = sx - x @ A.T - translation
            residual = t * x + (1 - t) * sx - z
            bound = residual.norm(dim=-1) / lower
            if bool((bound <= 0.5 * tolerance).all()):
                # 给精度转换留出余量，但最终验收仍使用用户指定的原始容差。
                returned = x.to(output_dtype)
                checked = returned.double()
                residual = t * checked + (1 - t) * evaluate_S(checked) - z
                bound = residual.norm(dim=-1) / lower
                if not bool((bound <= tolerance).all()):
                    raise RuntimeError(
                        "逆变换转回输出 dtype 后未通过位置误差检查；请使用 float64。"
                    )
                return returned, dict(
                    iterations=step,
                    max_position_error_bound=float(bound.max()),
                    max_residual=float(residual.norm(dim=-1).max()),
                )
            if step < limit:
                x = torch.linalg.lu_solve(LU, pivots, (rhs - (1 - t) * gx).unsqueeze(-1)).squeeze(
                    -1
                )
        raise RuntimeError(
            f"逆变换 {limit} 次后未达容差，最大位置误差上界={float(bound.max()):.3e}。"
        )


def load_static(folder):
    """Load a frozen endpoint deformation and its PCA coordinate transform."""
    saved = torch.load(folder / "frame.pt", map_location="cpu", weights_only=True)
    state = saved["state"]
    frame = COTFrame(len(state["A"]), A=state["A"], b=state["translation"])
    frame.load_state_dict(state)
    return frame.eval().requires_grad_(False), saved["norm"]


def compute_cot_plans(
    X,
    t_train,
    barcode=None,
    landmarks=None,
    alpha=0.95,
    lambda_landmark=8.0,
    beta_elastic=0.003,
    lambda_u_l2=0.0,
    lambda_proximal=0.01,
    width=48,
    depth=2,
    kappa=0.65,
    affine_ridge=0.03,
    static_warmup=300,
    static_rounds=6,
    static_steps=200,
    lr=0.002,
    elastic_batch=24,
    min_cells=1,
    max_plan_entries=4_000_000,
    device="cpu",
    dtype=torch.float64,
    seed=19,
    progress=True,
    ot_max_iter=1_000_000,
    global_ot=solve_balanced_ot,
):
    """逐相邻区间交替优化静态形变与平衡 OT 计划。"""
    arrays, times = [as_numpy(x) for x in X], as_numpy(t_train)
    if barcode is not None and landmarks is not None:
        raise ValueError("barcode 与 landmarks 二选一，避免重复监督。")
    for xx, yy in zip(arrays[:-1], arrays[1:]):
        if len(xx) * len(yy) > max_plan_entries:
            raise ValueError(f"{len(xx)}×{len(yy)} 超过 max_plan_entries={max_plan_entries}。")
    device = torch.device(device)
    devices = (
        [device.index if device.index is not None else torch.cuda.current_device()]
        if device.type == "cuda"
        else []
    )
    cot_plans, frames, total_action = [], [], 0.0
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        for i in tqdm(range(len(times) - 1), desc="Computing COT plans...", disable=not progress):
            xx, yy = arrays[i], arrays[i + 1]
            d = xx.shape[1]
            info = dict(n_clones=0, n_landmarks=0)
            lm = (np.empty((0, d)), np.empty((0, d)), np.empty(0))
            if barcode is not None:
                *lm, info = build_clone_supervision(
                    xx, yy, barcode[i], barcode[i + 1], min_cells, max_plan_entries, True
                )
                if not info["n_clones"]:
                    warnings.warn(
                        f"区间 {i} 没有可用共享 clone，将不使用 lineage 损失。", stacklevel=2
                    )
            elif landmarks is not None and landmarks[i] is not None:
                item = landmarks[i]
                l0, l1 = as_numpy(item[0]), as_numpy(item[1])
                ww = probabilities(item[2] if len(item) == 3 else None, len(l0))
                lm = (l0, l1, ww)
                info["n_landmarks"] = len(l0)
            x0, x1, lm0, lm1, weights = [
                torch.as_tensor(a, device=device, dtype=dtype) for a in (xx, yy, *lm)
            ]
            A, b, shrink = initialize_affine(x0, x1, lm0, lm1, weights, alpha, affine_ridge, 256)
            # The balanced benchmark drew these weights in float32 before fitting the frame in float64.
            frame = COTFrame(
                d, alpha, width, depth, kappa=kappa, A=A, b=b, branch_init_dtype=torch.float32
            )
            optimizer = torch.optim.Adam(frame.parameters(), lr=lr)
            gen = torch.Generator(device=device).manual_seed(seed + 1000 + i)
            bounds = torch.cat([x0, x1, lm0, lm1])
            low, high = bounds.amin(0), bounds.amax(0)
            pad = 0.15 * (high - low).clamp_min(0.25)
            low, high = low - pad, high + pad

            def quadrature():
                """从数据包围盒均匀抽取弹性能求积点。"""
                r = torch.rand((elastic_batch, d), generator=gen, device=device, dtype=dtype)
                return low + r * (high - low)

            eval_points = quadrature()

            def landmark_loss():
                """计算各 clone 等权的位移监督平方损失。"""
                if not len(lm0):
                    return x0.new_zeros(())
                return (weights * (frame.u(lm0) - (lm1 - lm0)).square().sum(-1)).sum()

            def take_step(bary=None, rows=None, old_u=None):
                """固定运输计划，更新一次形变并执行谱范数投影。"""
                optimizer.zero_grad(set_to_none=True)
                ux = frame.u(x0)
                loss = lambda_landmark * landmark_loss()  # landmark 监督损失
                if bary is not None:
                    loss = (
                        loss + frame.alpha * (rows * (ux - (bary - x0)).square().sum(-1)).sum()
                    )  # 运输损失
                if lambda_u_l2:
                    loss = loss + lambda_u_l2 * ux.square().sum(-1).mean()  # 位移 L2 正则
                if beta_elastic:
                    loss = loss + beta_elastic * elastic_energy(frame, quadrature())  # 弹性能
                if old_u is not None and lambda_proximal:
                    loss = loss + lambda_proximal * (ux - old_u).square().sum(-1).mean()  # 近端正则
                if loss.requires_grad:
                    loss.backward()
                    nn.utils.clip_grad_norm_(frame.parameters(), 10.0, error_if_nonfinite=True)
                    optimizer.step()
                    frame.project_()

            def objective(plan):
                """计算完整静态目标，用于记录训练结果。"""
                with torch.no_grad():
                    transport = float((plan * coupled_cost(frame, x0, x1)).sum())
                    landmark = float(landmark_loss())
                    l2 = float(frame.u(x0).square().sum(-1).mean())
                    elastic = float(elastic_energy(frame, eval_points)) if beta_elastic else 0.0
                return dict(
                    transport=transport,
                    landmark=landmark,
                    elastic=elastic,
                    u_l2=l2,
                    objective=transport
                    + lambda_landmark * landmark
                    + beta_elastic * elastic
                    + lambda_u_l2 * l2,
                )

            if len(lm0):
                for _ in range(static_warmup):
                    take_step()
            for outer in range(static_rounds):
                with torch.no_grad():
                    plan = global_ot(coupled_cost(frame, x0, x1), numItermax=ot_max_iter)
                    P = torch.as_tensor(plan, device=device, dtype=dtype)
                    rows = P.sum(1)
                    bary = P @ x1 / rows[:, None]
                    old_u = frame.u(x0).detach()
                for _ in range(static_steps):
                    take_step(bary, rows, old_u)
                frame.history.append(dict(round=outer + 1, **objective(P)))
            # 最后再解一次：返回的 P 必须对应最终形变，不能使用上一轮旧计划。
            with torch.no_grad():
                plan = global_ot(coupled_cost(frame, x0, x1), numItermax=ot_max_iter)
                P = torch.as_tensor(plan, device=device, dtype=dtype)
            final = objective(P)
            frame.eval().requires_grad_(False)
            frame.zero_grad(set_to_none=True)  # 清除静态阶段遗留的梯度，再作为冻结 teacher 返回。
            frame.static_info = dict(
                info,
                **final,
                **frame.audit(),
                affine_shrink=shrink,
                t_start=float(times[i]),
                t_end=float(times[i + 1]),
                marginal_error=marginal_error(plan, 1 / len(xx), 1 / len(yy)),
            )
            total_action += final["objective"]
            cot_plans.append(plan)
            frames.append(frame)
    return cot_plans, frames, total_action
