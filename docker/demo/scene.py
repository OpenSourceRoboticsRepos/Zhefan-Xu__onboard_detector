"""Deterministic synthetic depth scenes (ray casting) with exact ground truth.

Not the authors' data: rooms, walkers and the D435-like noise are ours.
"""
import json

import numpy as np
import rosbag
import rospy
import yaml
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import Image

W, H, FPS, T0 = 640, 480, 30.0, 100.0
STEREO_FB = 387.15 * 0.05  # focal length times the 50 mm baseline of a D435
SUBPIXEL = 0.08  # disparity noise, pixels

SCENES = {  # name: (seed, walkers, moving camera, seconds)
    "s1": (1, 1, False, 20), "s2": (2, 2, False, 20), "s3": (3, 3, False, 20),
    "s4": (4, 1, True, 20), "s5": (5, 2, True, 20), "s6": (6, 3, True, 20),
    "s7": (7, 0, True, 20), "demo": (11, 1, True, 10),
}


def rot(roll, pitch, yaw):
    cr, sr, cp, sp = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def quat(m):
    """Rotation matrix to quaternion x, y, z, w (largest-component method)."""
    k = np.array([
        [m[0, 0] - m[1, 1] - m[2, 2], 0, 0, 0],
        [m[1, 0] + m[0, 1], m[1, 1] - m[0, 0] - m[2, 2], 0, 0],
        [m[2, 0] + m[0, 2], m[2, 1] + m[1, 2], m[2, 2] - m[0, 0] - m[1, 1], 0],
        [m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1], np.trace(m)]]) / 3.0
    vals, vecs = np.linalg.eigh(k)
    q = vecs[:, np.argmax(vals)]
    return q if q[3] >= 0 else -q


def static_objects(rng):
    sizes = [(0.4, 0.4, 2.4), (0.5, 0.5, 1.7), (0.6, 0.5, 0.9)][:rng.integers(2, 4)]
    objs = []
    while len(objs) < len(sizes):
        c = np.array([rng.uniform(2.2, 4.3), rng.uniform(-2.0, 2.0)])
        if all(np.linalg.norm(c - np.array(o[:2])) > 1.1 for o in objs):
            objs.append((c[0], c[1]) + sizes[len(objs)])
    return objs


def walker_path(rng, times, objs, others):
    """Constant-speed random waypoints, corners smoothed, clear of everything."""
    for _ in range(20000):
        speed = rng.uniform(0.7, 1.1)
        pts = [np.array([rng.uniform(2.0, 4.0), rng.uniform(-1.6, 1.6)])]
        length = 0.0
        while length < speed * (times[-1] - times[0] + 4):
            p = np.array([rng.uniform(1.9, 4.0), rng.uniform(-1.7, 1.7)])
            leg = np.linalg.norm(p - pts[-1])
            if leg > 1.4:
                pts.append(p)
                length += leg
        pts = np.array(pts)
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        dt = 1 / FPS
        t = np.arange(times[0] - 1, times[-1] + 1 + dt / 2, dt)
        raw = np.stack([np.interp(speed * (t - t[0]), s, pts[:, i]) for i in (0, 1)], 1)
        kern = np.exp(-0.5 * (np.arange(-30, 31) * dt / 0.25) ** 2)
        kern /= kern.sum()
        smooth = np.stack([np.convolve(raw[:, i], kern, "valid") for i in (0, 1)], 1)
        path = smooth[:len(times)]
        if len(path) < len(times):
            continue
        near_obj = any(np.min(np.linalg.norm(path - np.array(o[:2]), axis=1)) < 0.75 for o in objs)
        near_other = any(np.min(np.linalg.norm(path - o, axis=1)) < 0.9 for o in others)
        if not near_obj and not near_other:
            return path
    return None


def grouped_path(rng, times, objs, others):
    """Same idea for scenes with several walkers: legs are added one by one, with backtracking."""
    speed, dt = rng.uniform(0.7, 1.1), 1 / FPS
    need = len(times) + 62
    pad = [np.concatenate([np.repeat(o[:1], 30, 0), o, np.repeat(o[-1:], 40, 0)]) for o in others]

    def clear(p, k):
        """p: positions from sample k on."""
        return (all(np.min(np.linalg.norm(p - np.array(o[:2]), axis=1)) >= 0.70 for o in objs)
                and all(np.min(np.linalg.norm(p - o[k:k + len(p)], axis=1)) >= 0.80 for o in pad if k < len(o)))

    legs = [np.array([[rng.uniform(1.8, 4.5), rng.uniform(-2.2, 2.2)]])]
    if not clear(legs[0], 0):
        return None
    for _ in range(1500):
        k = sum(len(leg) for leg in legs)
        if k >= need:
            break
        for _ in range(60):
            p, a = np.array([rng.uniform(1.8, 4.5), rng.uniform(-2.2, 2.2)]), legs[-1][-1]
            dist = np.linalg.norm(p - a)
            if dist < 1.0:
                continue
            steps = np.arange(1, int(dist / (speed * dt)) + 1)[:, None] * speed * dt
            leg = (a + steps * (p - a) / dist)[:need - k]
            if clear(leg, k):
                legs.append(leg)
                break
        else:
            del legs[max(1, len(legs) - int(rng.integers(1, 4))):]
    raw = np.concatenate(legs)
    if len(raw) < need:
        return None
    kern = np.exp(-0.5 * (np.arange(-30, 31) * dt / 0.25) ** 2)
    kern /= kern.sum()
    path = np.stack([np.convolve(raw[:, i], kern, "valid") for i in (0, 1)], 1)[:len(times)]
    near = any(np.min(np.linalg.norm(path - np.array(o[:2]), axis=1)) < 0.65 for o in objs)
    near = near or any(np.min(np.linalg.norm(path - o, axis=1)) < 0.75 for o in others)
    return None if near else path


def hit_box(o, d, lo, hi):
    with np.errstate(divide="ignore", invalid="ignore"):
        a, b = (lo - o) / d, (hi - o) / d
    near = np.nanmax(np.minimum(a, b), axis=-1)
    far = np.nanmin(np.maximum(a, b), axis=-1)
    return np.where((near <= far) & (near > 0.05), near, np.inf)


def hit_cylinder(o, d, centre, axes, yaw, zlim):
    c, s = np.cos(yaw), np.sin(yaw)
    ox, oy = o[0] - centre[0], o[1] - centre[1]
    px, py = (c * ox + s * oy) / axes[0], (-s * ox + c * oy) / axes[1]
    dx = (c * d[..., 0] + s * d[..., 1]) / axes[0]
    dy = (-s * d[..., 0] + c * d[..., 1]) / axes[1]
    a, b, k = dx * dx + dy * dy, px * dx + py * dy, px * px + py * py - 1
    disc = b * b - a * k
    t = np.where(disc > 0, (-b - np.sqrt(np.maximum(disc, 0))) / a, np.inf)
    z = o[2] + np.where(np.isfinite(t), t, 0) * d[..., 2]
    return np.where((t > 0.05) & (z >= zlim[0]) & (z <= zlim[1]), t, np.inf)


def hit_sphere(o, d, centre, radius):
    oc = o - centre
    a, b, k = np.sum(d * d, -1), d @ oc, oc @ oc - radius ** 2
    disc = b * b - a * k
    t = np.where(disc > 0, (-b - np.sqrt(np.maximum(disc, 0))) / a, np.inf)
    return np.where(t > 0.05, t, np.inf)


def person(o, d, xy, yaw, phase):
    """1.70 m body: torso, head and two swinging legs."""
    t = hit_cylinder(o, d, xy, (0.13, 0.22), yaw, (0.80, 1.48))
    t = np.minimum(t, hit_sphere(o, d, np.array([xy[0], xy[1], 1.585]), 0.115))
    fwd, left = np.array([np.cos(yaw), np.sin(yaw)]), np.array([-np.sin(yaw), np.cos(yaw)])
    for side in (-1, 1):
        c = xy + side * 0.10 * left + side * 0.17 * np.sin(phase) * fwd
        t = np.minimum(t, hit_cylinder(o, d, c, (0.075, 0.075), yaw, (0.0, 0.82)))
    return t


def add_noise(depth, rng):
    """Stereo noise growing with depth^2, part of it correlated; shadows and holes."""
    coarse = rng.normal(size=(H // 8 + 2, W // 8 + 2))
    corr = np.kron(coarse, np.ones((8, 8)))[:H, :W]
    disp = STEREO_FB / depth
    xr = np.arange(W)[None, :] - disp
    later = np.minimum.accumulate(xr[:, ::-1], axis=1)[:, ::-1]
    shadow = np.zeros_like(depth, bool)
    shadow[:, :-1] = xr[:, :-1] >= later[:, 1:]
    err = SUBPIXEL * (0.8 * corr + 0.6 * rng.normal(size=depth.shape))
    out = STEREO_FB / np.maximum(disp + err, 0.5)
    out[shadow | (rng.random(depth.shape) < 0.01)] = 0
    return np.clip(np.round(out * 1000), 0, 65535).astype(np.uint16)


def make(name, cfg_file, bag_file, gt_file):
    seed, count, moving, seconds = SCENES[name]
    with open(cfg_file) as f:
        cfg = yaml.safe_load(f)
    fx, fy, cx, cy = cfg["depth_intrinsics"]
    b2c = np.array(cfg["body_to_camera"]).reshape(4, 4)
    n = int(seconds * FPS)
    times = np.arange(n) / FPS
    rng = np.random.default_rng(seed)
    for _ in range(3000):  # draw layouts until every walker finds a free path
        objs, paths = static_objects(rng), []
        for _ in range(count):
            p = (walker_path if count == 1 else grouped_path)(rng, times, objs, paths)
            if p is None:
                break
            paths.append(p)
        if len(paths) == count:
            break
    else:
        raise RuntimeError("no free layout for scene " + name)
    vels = [np.gradient(p, 1 / FPS, axis=0) for p in paths]
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    rays = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u, float)], -1)
    background = None
    with rosbag.Bag(bag_file, "w") as bag, open(gt_file, "w") as gt:
        gt.write(json.dumps({"scene": name, "static": objs, "seconds": seconds}) + "\n")
        for i, t in enumerate(times):
            m = float(moving)
            r = rot(m * 0.03 * np.sin(1.3 * t), m * 0.03 * np.sin(1.1 * t + 1), m * 0.2 * np.sin(0.5 * t))
            pos = np.array([m * 0.6 * np.sin(0.4 * t), m * 0.4 * np.sin(0.55 * t), 1.0 + m * 0.05 * np.sin(0.8 * t)])
            rc, o = r @ b2c[:3, :3], r @ b2c[:3, 3] + pos
            d = rays @ rc.T
            if background is None or moving:
                # room: the first exit from the inside of a box
                with np.errstate(divide="ignore", invalid="ignore"):
                    lo, hi = np.array([-2.0, -3.2, 0.0]), np.array([6.5, 3.2, 2.9])
                    background = np.nanmin(np.maximum((lo - o) / d, (hi - o) / d), axis=-1)
                for x, y, sx, sy, sz in objs:
                    background = np.minimum(background, hit_box(
                        o, d, np.array([x - sx / 2, y - sy / 2, 0]), np.array([x + sx / 2, y + sy / 2, sz])))
            hits = [person(o, d, p[i], np.arctan2(w[i, 1], w[i, 0]), 2 * np.pi * 0.9 * t + k)
                    for k, (p, w) in enumerate(zip(paths, vels))]
            depth = background
            for h in hits:
                depth = np.minimum(depth, h)
            walkers = []
            for p, w, h in zip(paths, vels, hits):
                full = np.isfinite(h)
                c = rc.T @ (np.array([p[i, 0], p[i, 1], 1.0]) - o)
                walkers.append({
                    "x": p[i, 0], "y": p[i, 1], "vx": w[i, 0], "vy": w[i, 1], "depth": c[2],
                    "bearing": float(np.degrees(np.arctan2(c[0], c[2]))),
                    "visible": float((h[full] <= depth[full]).mean()) if full.any() else 0.0})
            gt.write(json.dumps({"t": T0 + t, "camera": o.tolist(), "walkers": walkers}) + "\n")
            stamp = rospy.Time.from_sec(T0 + t)
            img = Image(height=H, width=W, encoding="16UC1", step=2 * W, data=add_noise(depth, rng).tobytes())
            img.header.stamp, img.header.frame_id = stamp, "camera"
            pose = PoseStamped()
            pose.header.stamp, pose.header.frame_id = stamp, "map"
            pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = pos
            q = pose.pose.orientation
            q.x, q.y, q.z, q.w = quat(r)
            bag.write("/mavros/local_position/pose", pose, stamp)
            bag.write("/camera/depth/image_rect_raw", img, stamp)
