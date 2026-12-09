"""Phase 2: freeze the trained network and run Adam on the design inputs.

Step 1  function : the trained EnergyNet with theta* frozen, fed by Geometry.features(...)
Step 2  loss     : L(x) = w_h*heating(x) + w_c*cooling(x)
                          + lam_t * [ max(0, cost(x)/B - 1)^2
                                    + max(0, footprint(x)/F_max - 1)^2
                                    + max(0, (g_min - g)/G_MAX)^2 ]
                   where lam_t grows over the iterations (soft at first, strict at the end)
Step 3  optimize : Adam on the continuous inputs (compactness c, glazing g) for every
                   combination of the discrete options (height, orientation, glazing layout).

Both continuous inputs are rescaled to u in [0, 1] (c = lo + (hi-lo)*u_c, g = G_MAX*u_g) so one
learning rate suits both, and after every Adam step u is clamped back to [0, 1]: the design can
never leave the range the network was trained on. Several starting designs per combination,
spread across the compactness range, guard against local minima.
"""
from dataclasses import dataclass, field
from itertools import product

import numpy as np
import torch

from .design import DISTRIBUTIONS, GLAZING_MAX, ORIENTATIONS, Geometry, cost_k, footprint_m2


@dataclass
class Constraints:
    budget_k: float = 330.0        # $k, envelope + foundation
    max_footprint: float = 230.0   # m² of ground area the site allows
    min_glazing: float = 0.10      # daylight: glazing area as a fraction of floor area
    w_heat: float = 1.0            # weight on heating load (raise for cold climates)
    w_cool: float = 1.0            # weight on cooling load (raise for hot climates)


@dataclass
class Result:
    design: dict
    history: dict = field(repr=False)
    table: list = field(repr=False)


class DesignOptimizer:
    def __init__(self, model, x_scaler, y_scaler, geometry: Geometry | None = None):
        self.model = model.eval()
        for p in self.model.parameters():          # freeze theta*
            p.requires_grad_(False)
        self.geo = geometry or Geometry()
        self.xm, self.xs = (torch.tensor(v) for v in (x_scaler.mean, x_scaler.std))
        self.ym, self.ys = (torch.tensor(v) for v in (y_scaler.mean, y_scaler.std))

    # ---- forward pieces ---------------------------------------------------------------
    def predict(self, feats):
        """Raw features -> [heating, cooling] in kWh/m² per year."""
        return self.model((feats - self.xm) / self.xs) * self.ys + self.ym

    def evaluate(self, c, g, h, o, d, cons: Constraints):
        feats = self.geo.features(c, g, h, o, d)
        y = self.predict(feats)
        heat, cool = y[..., 0], y[..., 1]
        energy = cons.w_heat * heat + cons.w_cool * cool
        W, R = feats[..., 2], feats[..., 3]
        cost, fp = cost_k(W, R, g), footprint_m2(R)
        viol = {
            "cost": torch.relu(cost / cons.budget_k - 1),
            "footprint": torch.relu(fp / cons.max_footprint - 1),
            "daylight": torch.relu((cons.min_glazing - g) / GLAZING_MAX),
        }
        return dict(heat=heat, cool=cool, energy=energy, cost=cost, footprint=fp, viol=viol)

    # ---- search ------------------------------------------------------------------------
    def run(self, cons: Constraints, *, iters=600, lr=0.02, lr_decay=0.995, lam_start=1e2,
            lam_end=1e5, starts=7, tol=2e-3):
        combos = [(h, o, d) for h in sorted(self.geo.groups) for o in ORIENTATIONS for d in DISTRIBUTIONS]
        rows = [(h, o, d) for (h, o, d) in combos for _ in range(starts)]
        H = torch.tensor([r[0] for r in rows]); O = torch.tensor([float(r[1]) for r in rows])
        D = torch.tensor([float(r[2]) for r in rows])
        lo = torch.tensor([self.geo.c_range(h)[0] for h in H.tolist()])
        hi = torch.tensor([self.geo.c_range(h)[1] for h in H.tolist()])

        u0 = torch.linspace(0.05, 0.95, starts).repeat(len(combos))   # spread starting designs
        u = torch.stack([u0, torch.full_like(u0, 0.5)], dim=1).requires_grad_(True)
        opt = torch.optim.Adam([u], lr=lr, betas=(0.9, 0.999), eps=1e-8)
        sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=lr_decay)

        def decode(u):
            return lo + (hi - lo) * u[:, 0], GLAZING_MAX * u[:, 1]

        hist = {"loss": [], "energy": [], "c": [], "g": [], "lam": []}
        for t in range(iters):
            # penalty weight grows from lam_start to lam_end: explore freely early, then
            # enforce the constraints firmly (a larger lambda leaves less violation)
            lam = lam_start * (lam_end / lam_start) ** (t / (iters - 1))
            c, g = decode(u)
            out = self._eval_rows(c, g, H, O, D, cons)
            penalty = sum(v ** 2 for v in out["viol"].values())
            loss = out["energy"] + lam * penalty
            opt.zero_grad()
            loss.sum().backward()                                    # each row is independent
            opt.step()
            sched.step()
            with torch.no_grad():
                u.clamp_(0.0, 1.0)                                   # stay inside the data range
            hist["loss"].append(loss.detach().numpy().copy())
            hist["energy"].append(out["energy"].detach().numpy().copy())
            hist["c"].append(c.detach().numpy().copy())
            hist["g"].append(g.detach().numpy().copy())
            hist["lam"].append(lam)

        with torch.no_grad():
            c, g = decode(u)
            out = self._eval_rows(c, g, H, O, D, cons)
        feasible = torch.stack(list(out["viol"].values())).max(0).values <= tol
        table = []
        for i, (h, o, d) in enumerate(rows):
            table.append(dict(height=h, orientation=ORIENTATIONS[o], glazing_layout=DISTRIBUTIONS[d],
                              compactness=float(c[i]), glazing=float(g[i]), heating=float(out["heat"][i]),
                              cooling=float(out["cool"][i]), energy=float(out["energy"][i]),
                              cost_k=float(out["cost"][i]), footprint=float(out["footprint"][i]),
                              feasible=bool(feasible[i]), run=i))
        ok = [r for r in table if r["feasible"]]
        best = min(ok, key=lambda r: r["energy"]) if ok else None
        for k in hist:
            hist[k] = np.stack(hist[k])
        return Result(design=best, history=hist, table=table)

    def _eval_rows(self, c, g, H, O, D, cons):
        # Rows mix both heights (each height has its own shape table), so evaluate per height
        # group and stitch the results back into row order with cat (keeps autograd intact).
        idx_all = torch.arange(len(c))
        parts = []
        for h in torch.unique(H).tolist():
            m = H == h
            o = self.evaluate(c[m], g[m], h, O[m], D[m], cons)
            parts.append((idx_all[m], o))
        order = torch.cat([p[0] for p in parts]).argsort()
        cat = lambda key, sub=None: torch.cat([(p[1][key] if sub is None else p[1][key][sub]) for p in parts])[order]
        return dict(heat=cat("heat"), cool=cat("cool"), energy=cat("energy"), cost=cat("cost"),
                    footprint=cat("footprint"),
                    viol={k: cat("viol", k) for k in ("cost", "footprint", "daylight")})

    # ---- brute-force check -------------------------------------------------------------
    @torch.no_grad()
    def grid_search(self, cons: Constraints, n_c=221, n_g=161, tol=2e-3):
        """Evaluate the frozen network on a fine grid; used only to check the optimizer."""
        best = None
        for h in sorted(self.geo.groups):
            lo, hi = self.geo.c_range(h)
            cc, gg = torch.meshgrid(torch.linspace(lo, hi, n_c), torch.linspace(0, GLAZING_MAX, n_g), indexing="ij")
            cc, gg = cc.reshape(-1), gg.reshape(-1)
            for o, d in product(ORIENTATIONS, DISTRIBUTIONS):
                out = self.evaluate(cc, gg, h, float(o), float(d), cons)
                feas = torch.stack(list(out["viol"].values())).max(0).values <= tol
                if not feas.any():
                    continue
                e = torch.where(feas, out["energy"], torch.tensor(float("inf")))
                i = int(e.argmin())
                if best is None or float(e[i]) < best["energy"]:
                    best = dict(height=h, orientation=ORIENTATIONS[o], glazing_layout=DISTRIBUTIONS[d],
                                compactness=float(cc[i]), glazing=float(gg[i]), energy=float(e[i]),
                                cost_k=float(out["cost"][i]), footprint=float(out["footprint"][i]))
        return best
