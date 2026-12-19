"""Minimum-time raceline on a fine mesh, as a second step after make_raceline.py.

    python refine_raceline.py params/refine_e7_fifth_v3.yaml [--tag refined_mu044] [--mue 0.44]

main_globaltraj_f110.py solves at 1.25 m steps, too coarse for a hairpin: on e7_fifth_v3 it planned a
0.45 m radius where the car needs 0.9 m, with 2 m of the hallway unused. This solves the same track
(inputs/tracks/<map>.csv, maps/<map>) at 0.2 m steps with a point mass in the path's frame:
friction circle, the speed limiter's accelerations, a minimum turning radius, a steering rate, and
extra room from the edges that grows with speed. `zones` hold grip back or keep room where the car
has run wide. Optional `steer_model` turns the fixed minimum radius into the car's measured one,
which grows with speed (understeer), so tight bends become slow bends instead of infeasible ones;
optional `edge_margin_by_speed` lets the car run closer to the edges where it is slow. Writes the same files as make_raceline.py into outputs/<tag>/<map>/<direction>/ and
the reports. It never exports to the stack: a person looks at the report first.
"""
import argparse
import os

import casadi as ca
import numpy as np
import yaml
from PIL import Image
from scipy import interpolate
from scipy.ndimage import distance_transform_edt, gaussian_filter1d

import car_profile
import raceline_export
import report

HERE = os.path.dirname(os.path.abspath(__file__))
STEP = 0.2           # [m] mesh of the optimization
EXPORT_STEP = 0.15   # [m] spacing of the exported points, as in f110.ini


class EdgeMap:
    """Distance to the nearest drawn edge, from the clean ring map."""

    def __init__(self, name):
        with open(os.path.join(HERE, "maps", name + ".yaml")) as f:
            meta = yaml.safe_load(f)
        img = np.array(Image.open(os.path.join(HERE, "maps", meta["image"])).convert("L"))
        self.res, self.origin, self.rows, self.cols = meta["resolution"], meta["origin"], img.shape[0], img.shape[1]
        self.dist = distance_transform_edt(img > 250) * self.res

    def __call__(self, x, y):
        col = ((x - self.origin[0]) / self.res).astype(int).clip(0, self.cols - 1)
        row = self.rows - 1 - ((y - self.origin[1]) / self.res).astype(int).clip(0, self.rows - 1)
        return self.dist[row, col]


def reference(centerline, edges, smoothing):
    """Smooth closed reference line at STEP spacing, with the room to the edges along its normals."""
    xy = np.vstack([centerline[:, :2], centerline[:1, :2]])
    tck, _ = interpolate.splprep(xy.T, per=1, s=smoothing)
    fine = np.linspace(0, 1, 20001)
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(np.array(interpolate.splev(fine, tck)), axis=1)))]
    n = int(round(s[-1] / STEP))
    u = np.interp(np.arange(n) * s[-1] / n, s, fine)
    (x, y), (dx, dy), (ddx, ddy) = [interpolate.splev(u, tck, der=d) for d in range(3)]
    q = np.hypot(dx, dy)
    ref = {"n": n, "h": s[-1] / n, "x": x, "y": y, "nx": -dy / q, "ny": dx / q, "kappa": (dx * ddy - dy * ddx) / q ** 3}
    d = np.arange(0, 3.5, 0.02)
    for key, sign in (("left", 1), ("right", -1)):
        hit = edges(x[:, None] + sign * d * ref["nx"][:, None], y[:, None] + sign * d * ref["ny"][:, None]) <= 0
        ref[key] = d[np.where(hit.any(1), hit.argmax(1), len(d) - 1)]
    return ref


def apply_room(ref, rooms, hard):
    """Keep at least `right_m` / `left_m` from the car's centre to that edge inside a box, as far as it fits."""
    for z in rooms:
        (x0, x1), (y0, y1) = z["x"], z["y"]
        inside = (ref["x"] > x0) & (ref["x"] < x1) & (ref["y"] > y0) & (ref["y"] < y1)
        for side in ("left", "right"):
            if side + "_m" in z:
                cut = gaussian_filter1d(np.where(inside, z[side + "_m"] - hard, 0.0), 4, mode="wrap")
                ref[side] = ref[side] - np.minimum(cut, np.maximum(ref["left"] + ref["right"] - 2 * hard - 0.06, 0))


def follow_offsets(ref, line_xy):
    """Offset of an existing raceline from the reference, along each reference normal (nan where not found)."""
    out = np.full(ref["n"], np.nan)
    for i in range(ref["n"]):
        dx, dy = line_xy[:, 0] - ref["x"][i], line_xy[:, 1] - ref["y"][i]
        tau, eta = dx * ref["ny"][i] - dy * ref["nx"][i], dx * ref["nx"][i] + dy * ref["ny"][i]
        near = np.hypot(dx, dy) < 3.0
        idx = np.flatnonzero(near[:-1] & near[1:] & (np.sign(tau[:-1]) != np.sign(tau[1:])))
        if len(idx):
            j = idx[np.argmin(np.abs(eta[idx]))]
            f = tau[j] / (tau[j] - tau[j + 1])
            out[i] = eta[j] + f * (eta[j + 1] - eta[j])
    return out


def follow_weights(ref, follow):
    """1 where the solution must stay on the followed line, 0 inside the free boxes, smooth between."""
    free = np.zeros(ref["n"], bool)
    for (x0, x1), (y0, y1) in ((b["x"], b["y"]) for b in follow["free"]):
        free |= (ref["x"] > x0) & (ref["x"] < x1) & (ref["y"] > y0) & (ref["y"] < y1)
    return gaussian_filter1d(np.where(free, 0.0, 1.0), follow.get("blend_m", 1.5) / ref["h"], mode="wrap")


def hard_margin(cfg, half_width, edge_margin, v, lib=np):
    """Hard distance from the line to an edge: half the car plus a margin, smaller where the car is slow."""
    m = cfg.get("edge_margin_by_speed")
    if not m:
        return half_width + edge_margin + 0 * v
    return half_width + m["slow_m"] + (edge_margin - m["slow_m"]) * lib.tanh(v / m["speed_mps"])


def solve(ref, cfg, car, mue, hard, shrink, seed):
    n_pts, h, kr, lim = ref["n"], ref["h"], ref["kappa"], car["limits"]
    grip = np.ones(n_pts)
    for z in cfg.get("grip_zones", []):
        near = np.hypot(ref["x"] - z["at"][0], ref["y"] - z["at"][1]) < z["radius_m"]
        grip = np.minimum(grip, np.where(near, z["factor"], 1.0))
    grip = gaussian_filter1d(grip, 3, mode="wrap") * mue * car_profile.G

    o = ca.Opti()
    n, xi, v, k, a, short = [o.variable(n_pts) for _ in range(6)]   # offset, heading, speed, curvature, accel, missing room
    nxt = lambda z: ca.vertcat(z[1:], z[0])                          # noqa: E731  (the lap is closed)
    stretch = (1 - n * kr) / ca.cos(xi)                              # path length per reference length
    dt = h * stretch / v
    o.subject_to(nxt(n) - n == 0.5 * h * ((1 - n * kr) * ca.tan(xi) + nxt((1 - n * kr) * ca.tan(xi))))
    o.subject_to(nxt(xi) - xi == 0.5 * h * ((k * stretch - kr) + nxt(k * stretch - kr)))
    o.subject_to(nxt(v) ** 2 - v ** 2 == 0.5 * h * (stretch + nxt(stretch)) * (a + nxt(a)))
    k_max, step_t = 1.0 / cfg["min_radius_m"], 0.5 * (dt + nxt(dt))
    o.subject_to(o.bounded(-k_max, k, k_max))
    sm = cfg.get("steer_model")
    if sm:   # steering the car needs: wheelbase * curvature + understeer * sideways accel, within plan_steer_rad
        o.subject_to(k ** 2 * (sm["wheelbase_m"] + sm["understeer_rad_per_mps2"] * v ** 2) ** 2
                     <= sm["plan_steer_rad"] ** 2)
    o.subject_to(o.bounded(-cfg["max_curvature_rate"] * step_t, nxt(k) - k, cfg["max_curvature_rate"] * step_t))
    o.subject_to(o.bounded(-lim["max_decel_mps2"], a, lim["max_accel_mps2"]))
    o.subject_to((a ** 2 + (v ** 2 * k) ** 2) / grip ** 2 <= 1)
    o.subject_to(o.bounded(0.8, v, lim["top_speed_mps"]))
    o.subject_to(o.bounded(-1.2, xi, 1.2))
    hard_v = hard(v, ca)
    o.subject_to(n <= ref["left"] - hard_v - shrink[:, 0])
    o.subject_to(-n <= ref["right"] - hard_v - shrink[:, 1])
    want = cfg["room_m"] + cfg["room_per_mps"] * v
    o.subject_to(short >= 0)
    o.subject_to(ref["left"] - n >= want - short)
    o.subject_to(ref["right"] + n >= want - short)
    keep = 0
    if "follow_n" in ref:   # stay on an existing line outside the free boxes (soft, so its corners need not fit the limits)
        keep = cfg["follow"].get("weight", 200.0) * ca.sum1(ref["follow_w"] * (n - ref["follow_n"]) ** 2) * h
    o.minimize(ca.sum1(dt) + cfg["room_weight"] * ca.sum1(short ** 2 * dt)
               + 2e-3 * ca.sum1(((nxt(k) - k) / h) ** 2) * h + 2e-4 * ca.sum1((nxt(a) - a) ** 2) + keep)
    if seed is None:
        h0 = hard(np.full(n_pts, 1.5))
        seed = [np.clip((ref["left"] - ref["right"]) / 2, h0 - ref["right"], ref["left"] - h0),
                0.0, 1.5, np.clip(kr, -k_max, k_max), 0.0]
    for var, value in zip((n, xi, v, k, a, short), list(seed) + [0.2]):
        o.set_initial(var, value)
    o.solver("ipopt", {"print_time": 0}, {"print_level": 0, "max_iter": 1500, "tol": 1e-5, "acceptable_tol": 1e-4})
    sol = o.solve()
    return [np.array(sol.value(z)).ravel() for z in (n, xi, v, k, a)]


def refine(ref, edges, cfg, car, mue, hard):
    """Solve, then cut the corridor where the nearest edge (any direction) is closer than `hard`; repeat."""
    shrink, seed = np.zeros((ref["n"], 2)), None
    for _ in range(5):
        seed = solve(ref, cfg, car, mue, hard, shrink, seed)
        x, y = ref["x"] + seed[0] * ref["nx"], ref["y"] + seed[0] * ref["ny"]
        missing = hard(seed[2]) - 0.015 - edges(x, y)
        if missing.max() <= 0:
            break
        old = shrink.copy()
        for i in np.flatnonzero(missing > 0):
            side = 0 if ref["left"][i] - seed[0][i] < ref["right"][i] + seed[0][i] else 1
            near = (np.arange(i - 2, i + 3)) % ref["n"]
            shrink[near, side] = np.maximum(shrink[near, side], old[i, side] + missing[i] + 0.015)
    return x, y, seed[2], seed[3]


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("settings", help="params/refine_<track>.yaml")
    p.add_argument("--tag", help="outputs/<tag>/ (default: the settings' tag)")
    p.add_argument("--mue", type=float, help="override the settings' grip")
    args = p.parse_args()
    with open(args.settings) as f:
        cfg = yaml.safe_load(f)
    name, direction, mue = cfg["map"], cfg["direction"], args.mue or cfg["mue"]
    car = car_profile.load(os.path.join(HERE, cfg["car"]))
    car["grip"].update(mue=mue, safety_factor=1.0)
    half, margin = car["car"]["width_m"] / 2, car["track"]["edge_margin_m"]
    hard = lambda v, lib=np: hard_margin(cfg, half, margin, v, lib)   # noqa: E731

    center = np.loadtxt(os.path.join(HERE, "inputs", "tracks", name + ".csv"), delimiter=",", comments="#")[:, :4]
    if raceline_export.direction_of(center[:, :2]) != direction:
        center = np.flipud(center)[:, [0, 1, 3, 2]]
    edges = EdgeMap(name)
    ref = reference(center, edges, cfg["reference_smoothing"])
    apply_room(ref, cfg.get("room_zones", []), half + margin)
    followed = None
    if "follow" in cfg:   # re-solve only inside the free boxes; keep the followed line's path and speeds elsewhere
        followed = np.loadtxt(os.path.join(HERE, cfg["follow"]["raceline"]), delimiter=",", skiprows=1)
        nf = follow_offsets(ref, followed[:, :2])
        idx = np.arange(ref["n"])
        ref["follow_n"] = np.interp(idx, idx[~np.isnan(nf)], nf[~np.isnan(nf)], period=ref["n"])
        ref["follow_w"] = follow_weights(ref, cfg["follow"])
    x, y, v, _ = refine(ref, edges, cfg, car, mue, hard)
    if followed is not None:
        near = np.array([np.argmin(np.hypot(followed[:, 0] - px, followed[:, 1] - py)) for px, py in zip(x, y)])
        w = ref["follow_w"]
        v = np.where(w > 0.5, followed[near, 2], v)
        ds = np.hypot(np.diff(x, append=x[0]), np.diff(y, append=y[0]))
        lim = car["limits"]
        # acceleration and braking limits across the joins only (within 10 m of a free box), so the
        # followed line's speeds stay exactly as they are elsewhere
        near = gaussian_filter1d((w < 0.99).astype(float), 10.0 / ref["h"], mode="wrap") > 1e-3
        for _ in range(2):
            for i in range(1, len(v) + 1):
                if near[i % len(v)]:
                    v[i % len(v)] = min(v[i % len(v)], np.sqrt(v[i - 1] ** 2 + 2 * lim["max_accel_mps2"] * ds[i - 1]))
            for i in range(len(v) - 1, -1, -1):
                if near[i]:
                    v[i] = min(v[i], np.sqrt(v[(i + 1) % len(v)] ** 2 + 2 * lim["max_decel_mps2"] * ds[i]))

    # export spacing; curvature from a periodic spline through the solution
    pts = np.column_stack([x, y, v])
    pts = np.vstack([pts, pts[:1]])
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(pts[:, :2], axis=0).T))]
    spline = interpolate.CubicSpline(s, pts[:, :2], bc_type="periodic")
    g = np.arange(int(round(s[-1] / EXPORT_STEP))) * s[-1] / int(round(s[-1] / EXPORT_STEP))
    xy, d1, d2, vx = spline(g), spline(g, 1), spline(g, 2), np.interp(g, s, pts[:, 2])
    kappa = (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / np.hypot(*d1.T) ** 3
    ds = s[-1] / len(g)
    lap = float(np.sum(2 * ds / (vx + np.roll(vx, -1))))
    traj = np.column_stack([g, xy, np.arctan2(d1[:, 1], d1[:, 0]), kappa, vx, np.zeros(len(g))])

    root = os.path.join(HERE, "outputs", args.tag or cfg["tag"])
    out = raceline_export.export(os.path.join(root, name, direction), direction, traj, center, lap,
                                 car_summary=car_profile.summary(car), width_veh=car["car"]["width_m"], map_name=name,
                                 extra={"opt_type": "refine_raceline", "refine": dict(cfg, mue=mue)})
    print("lap %.2f s, top %.2f m/s, slowest %.2f m/s, tightest radius %.2f m, clearance %.2f m, %d spot(s) under the margin"
          % (out["laptime_s"], out["top_speed_mps"], out["min_speed_mps"], 1 / np.abs(kappa).max(),
             out["min_edge_clearance_m"], len(out["below_margin"])))
    for path in report.make_report(name, [direction], root):
        print("report:", os.path.relpath(path, HERE))


if __name__ == "__main__":
    main()
