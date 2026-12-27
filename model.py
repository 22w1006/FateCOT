"""FateCOT4 velocity, conditional path teacher and binary branching SDE."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from utils import DEFAULT_Z, EPOCH_STEPS, STEPS, A, N, write_json

ARCHITECTURE = "5x256"


def make_network(seed, conditional=False, scalar=False, *, residual=False):
    """Use the 5×256 velocity trunk and separate 3×64 auxiliary and residual networks."""
    if conditional and (scalar or residual):
        raise ValueError("Only the primary velocity takes a destination code.")
    hidden = [64] * 3 if scalar or residual else [256] * 5
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        layers = []
        width = 51  # 50 PCs and time
        for size in hidden:
            layers.extend([nn.Linear(width, size), nn.SiLU()])
            width = size
        net = nn.Sequential(*layers, nn.Linear(width, 1 if scalar else 50))
        if conditional:
            # Start both arms with identical state/time weights and zero code weights.
            first = nn.Linear(101, hidden[0])
            with torch.no_grad():
                first.weight.zero_()
                first.weight[:, :51].copy_(net[0].weight)
                first.bias.copy_(net[0].bias)
            net[0] = first
    return net


class FateCOT4(nn.Module):
    """Velocity for a standardized PC state, scalar time and optional destination.

    The primary network models positive-mass sources. In simulation, sources
    with zero terminal mass are sorted last and receive an extra residual.
    Births and deaths use the source multiplier, never the training rate head.
    """

    def __init__(self, seed=17, use_z=DEFAULT_Z):
        super().__init__()
        self.use_z = use_z
        self.velocity = make_network(seed, conditional=use_z)
        self.residual = make_network(seed + 2, residual=True)

    @classmethod
    def from_checkpoint(cls, path, seed, device, arm):
        """Load either the conditional ('latent') or unconditional ('strong') velocity."""
        state = torch.load(path, weights_only=True, map_location="cpu")
        if arm not in ("latent", "strong") or (
            state["dataset"],
            state["seed"],
            state["arm"],
            state["steps"],
        ) != ("larry", seed, arm, EPOCH_STEPS):
            raise ValueError(f"Wrong checkpoint: {path}")
        net = cls(seed, use_z=arm == "latent").double()
        net.velocity.load_state_dict(state["base"])
        net.residual.load_state_dict(state["residual"])
        return net.eval().requires_grad_(False).to(device)

    def forward(self, x, t, code=None, nzero=0):
        if (code is not None) != self.use_z:
            raise ValueError("Supply a destination code exactly when use_z=True.")
        xt = torch.cat((x, x.new_full((len(x), 1), t)), dim=1)
        features = torch.cat((xt, code), dim=1) if self.use_z else xt
        v = self.velocity(features)
        if nzero:
            v[-nzero:] += self.residual(xt[-nzero:])
        return v


# Conditional positions and their time derivatives for flow matching.
class SpatialTeacher:
    def __init__(self, frame, device="cpu"):
        self.device = device
        export = lambda x: x.detach().to(device)
        self.A = export(frame.A)
        self.b = export(frame.translation)
        mix = export(frame.budget * frame.logits.softmax(0))
        (linear,) = frame.branches[0].layers
        first, second, last = frame.branches[1].layers
        self.Alin = export(linear.weight) * mix[0]
        self.shift = export(linear.bias) * mix[0] + export(last.bias) * mix[1]
        self.w1, self.b1 = export(first.weight), export(first.bias)
        self.w2, self.b2 = export(second.weight), export(second.bias)
        self.w3 = export(last.weight) * mix[1]
        self.lower = export(frame.m_A)
        self.budget = export(frame.budget)
        self.atol, self.rtol = frame.inverse_atol, frame.inverse_rtol
        self.limit = frame.inverse_max_iter
        self.grid_size = 256
        # A depends only on the static fit. The exact time-specific inverse
        # is a smooth matrix function. Interpolate it and refine each action
        # against the exact affine system; certify the full equations below.
        ts = torch.linspace(0, 1, self.grid_size + 1, dtype=torch.float64)[:, None, None]
        ident = torch.eye(frame.dim, dtype=torch.float64)

        def grid(A):
            mat = ts * ident + (1 - ts) * A.detach().cpu()
            return torch.linalg.inv(mat).to(device)

        self.K = grid(self.A)
        self.B = self.A + self.Alin
        self.KB = grid(self.B)

    def inverse_grid(self, t, grid):
        coord = t.flatten() * self.grid_size
        base = torch.floor(coord).to(torch.long).clamp(1, self.grid_size - 2)
        f = (coord - base)[:, None, None]
        return (
            (-f * (f - 1) * (f - 2) / 6) * grid[base - 1]
            + ((f + 1) * (f - 1) * (f - 2) / 2) * grid[base]
            + (-(f + 1) * f * (f - 2) / 2) * grid[base + 1]
            + ((f + 1) * f * (f - 1) / 6) * grid[base + 2]
        )

    def branch(self, x):
        hidden = (x @ self.w1.T + self.b1).tanh()
        act = (hidden @ self.w2.T + self.b2).tanh()
        return x @ self.Alin.T + self.shift + act @ self.w3.T, hidden, act

    @torch.no_grad()
    def __call__(self, x, y, t):
        x, y, t = [q.to(self.device) for q in (x, y, t)]
        u = 1 - t
        sx = x @ self.A.T + self.b + self.branch(x)[0]
        z = u * sx + t * y
        rhs = z - u * self.b
        K = self.inverse_grid(t, self.K)
        apply = lambda matrix, r: (matrix @ r.unsqueeze(-1)).squeeze(-1)

        def solve_affine(r):
            approx = apply(K, r)
            # One correction with the exact matrix removes interpolation error.
            return approx + apply(K, r - (t * approx + u * (approx @ self.A.T)))

        point = solve_affine(rhs)
        lower = self.lower - u * self.budget
        tol = 0.5 * (self.atol + self.rtol * z.norm(dim=1))
        group_size = 256 if len(x) % 256 == 0 else len(x)
        finished = torch.zeros((len(x) // group_size,), dtype=torch.bool, device=self.device)
        for _ in range(self.limit + 1):
            gx, hidden, act = self.branch(point)
            sp = point @ self.A.T + self.b + gx
            residual = t * point + u * sp - z
            finished |= (
                (residual.norm(dim=1) / lower.flatten() <= tol).reshape(-1, group_size).all(1)
            )
            if finished.all():
                break
            point = torch.where(
                finished.repeat_interleave(group_size)[:, None], point, solve_affine(rhs - u * gx)
            )
        else:
            raise ArithmeticError("Spatial position residual failed")
        rhs = y - sx - point + sp
        KB = self.inverse_grid(t, self.KB)
        v = apply(KB, rhs)
        for _ in range(self.limit + 1):
            jv = (
                (((v @ self.w1.T) * (1 - hidden.square())) @ self.w2.T) * (1 - act.square())
            ) @ self.w3.T
            residual = rhs - t * v - u * (v @ self.B.T + jv)
            if (residual.norm(dim=1) / lower.flatten() < 2e-11 * (1 + v.norm(dim=1))).all():
                break
            v += apply(KB, residual)
        else:
            raise ArithmeticError("Spatial velocity residual failed")
        return point.cpu(), v.cpu()


# The same source-wise growth law is used with and without z.
@dataclass(frozen=True)
class Variant:
    use_z: bool

    def __post_init__(self):
        if type(self.use_z) is not bool:
            raise ValueError("use_z must be a boolean.")

    @property
    def name(self):
        return "source_exp_z" if self.use_z else "source_exp_no_z"


DEFAULT = Variant(DEFAULT_Z)
VARIANTS = (Variant(True), Variant(False))


def step_ratios(g):
    """Zero rows use m(t)=1-t, including certain death in the last step."""
    if not (torch.isfinite(g).all() and (g >= 0).all()):
        raise ValueError("Invalid source mass")
    remaining = torch.arange(STEPS, 0, -1, dtype=g.dtype, device=g.device)
    survival = (remaining - 1) / remaining
    positive = (torch.where(g > 0, g, 1.0).log() / STEPS).exp()
    return torch.where(g > 0, positive, survival[:, None])


def draw_children(r, u):
    """Survive with probability R for R<1. Otherwise split with probability R-1."""
    return torch.where(r <= 1, (u < r).long(), 1 + (u >= 2 - r).long())


def variance(left, right):
    return (
        32
        * A**2
        * (right - left)
        * ((right + left) / 2 - (right * right + right * left + left * left) / 3)
    )


def advance(field, x, i, nzero, gen, codes=None, labels=None, omit_extinct=False):
    """Stochastic Heun with one integrated Gaussian increment at both evaluations."""
    t, h = i / STEPS, 1.0 / STEPS
    noise = (
        torch.randn(x.shape, device=x.device, generator=gen) * variance(t, (i + 1) / STEPS) ** 0.5
    )
    blocks = []
    for j in range(0, len(x), 65536):
        # After the last interior observation, blocks containing only certain D6
        # deaths have no effect on any survivor. Keep all RNG draws and all events.
        # When paths are recorded, integrate every parent up to actual extinction.
        if omit_extinct and j >= len(x) - nzero:
            blocks.append(x[j:])
            break
        end = min(len(x), j + 65536)
        local = max(0, end - max(j, len(x) - nzero))
        code = codes[labels[j:end]] if codes is not None else None
        points, dw = x[j:end], noise[j:end]
        first = field(points, t, code, local)
        last = field(points + h * first + dw, t + h, code, local)
        blocks.append(points + 0.5 * h * (first + last) + dw)
    return torch.cat(blocks)


class Branching:
    """Simulate batches of descendant trees for shared or unlabelled sources."""

    def __init__(self, d, folder, device, part, variant):
        self.variant = variant
        self.d, self.device = d, device
        filename, arm = ("latent.pt", "latent") if variant.use_z else ("E.pt", "strong")
        self.field = FateCOT4.from_checkpoint(folder / filename, d.seed, device, arm)
        self.stream_offset = {"shared": 0, "free": 500000}[part]
        rows = np.flatnonzero(d.shared if part == "shared" else ~d.shared)
        # Descendants are always gathered in parent order. The zero rows remain last.
        self.rows = rows[np.argsort(d.g[rows] == 0, kind="stable")]
        self.x0 = torch.as_tensor(d.x[self.rows], device=device)
        g = torch.as_tensor(d.g[self.rows], device=device)
        self.npos = int((g > 0).sum())
        self.ratios = step_ratios(g)
        self.codes = None
        if variant.use_z:
            self.codes = torch.as_tensor(np.vstack([d.centers, np.zeros(50)]), device=device)
            self.cdf = torch.as_tensor(d.probabilities(self.rows).cumsum(1), device=device)
            self.cdf[: self.npos, -1] = 1.0

    def rng(self, offset):
        return torch.Generator(device=self.device).manual_seed(
            self.d.seed + offset + self.stream_offset
        )

    def sample(self, root, gen):
        if not self.variant.use_z:
            return torch.full_like(root, -1)
        u = torch.rand((len(root), 1), device=self.device, generator=gen)
        return torch.searchsorted(self.cdf[root], u, right=True).flatten()

    @torch.no_grad()
    def batch(self, batch, reps=32, record=None):
        motion, jumps, marks = (
            self.rng(220000 + 2 * batch),
            self.rng(220001 + 2 * batch),
            self.rng(340000 + batch),
        )
        x = self.x0.repeat_interleave(reps, dim=0)
        index = torch.arange(len(x), device=self.device)
        root = index // reps
        z = self.sample(root, marks)
        birth = loss = switches = over = under = steps = 0
        high = x.new_zeros(())
        low = x.new_ones(())
        out = {}
        for i in range(STEPS):
            n = int((root < self.npos).sum())
            r = self.ratios[i, root]
            x = advance(
                self.field,
                x,
                i,
                len(x) - n,
                motion,
                self.codes,
                z,
                omit_extinct=record is None and i >= STEPS // 2,
            )
            u = torch.rand(r.shape, device=self.device, generator=jumps)
            num = draw_children(r, u)
            steps += len(r)
            high = torch.maximum(high, r.max())
            low = torch.minimum(low, r.min())
            over = over + (r > 2).sum()
            under = under + (r < 0).sum()
            size = int(num.sum())
            if not 0 < size < 900000:
                raise MemoryError(f"Unexpected population size {size}")
            if record is not None:
                record(i + 1, batch, reps, index, x, num, z)
            birth = birth + (num == 2).sum()
            loss = loss + (num == 0).sum()
            take = torch.repeat_interleave(num, output_size=size)
            x, root, index, z = x[take], root[take], index[take], z[take]
            if self.variant.use_z:
                fresh = torch.nonzero(take[1:] == take[:-1], as_tuple=True)[0] + 1
                new = self.sample(root[fresh], marks)
                switches = switches + (new != z[fresh]).sum()
                z[fresh] = new
            if i + 1 in (STEPS // 2, STEPS):
                tag = "mid" if i + 1 == STEPS // 2 else "end"
                out["x_" + tag] = self.d.raw(x)
                out["row_" + tag] = self.rows[root.cpu().numpy()]
                out["rep_" + tag] = (index % reps).cpu().numpy() + batch * reps
        assert len(x) == len(self.rows) * reps + int(birth) - int(loss)
        assert (root < self.npos).all() and torch.isfinite(high) and torch.isfinite(low)
        return out, dict(
            birth=int(birth),
            loss=int(loss),
            switches=int(switches),
            parent_steps=steps,
            max_r=float(high),
            min_r=float(low),
            above_two=int(over),
            below_zero=int(under),
        )


@torch.no_grad()
def predictions(d, folder, device, out, variant):
    parts = []
    stats = dict(method=variant.name, seed=d.seed)
    for part in ("shared", "free"):
        sim = Branching(d, folder, device, part, variant)
        stats[part] = []
        for b in range(N // 32):
            snap, events = sim.batch(b)
            parts.append(snap)
            stats[part].append(events)
            print(variant.name, d.seed, part, b, events["birth"], events["loss"], flush=True)
        del sim
        if device == "cuda":
            torch.cuda.empty_cache()
    write_json(out / "events.json", stats)
    for day, tag in ((4, "mid"), (6, "end")):
        x, row, rep = [
            np.concatenate([p.pop(k + "_" + tag) for p in parts]) for k in ("x", "row", "rep")
        ]
        if day == 6:
            assert (d.g[row] > 0).all()
        yield day, x, row, rep
        del x, row, rep
