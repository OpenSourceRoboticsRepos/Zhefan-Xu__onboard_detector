"""Errors of the published dynamic boxes against the ground truth (docker/criterion.txt)."""
import json

import numpy as np

GATE, LIMITS = 0.60, {"pos": 0.20, "vel": 0.35, "fp": 0.10, "recall": 0.50}


def load(out_file):
    """Join the k-th message of each topic: one callback publishes them all."""
    by = {}
    with open(out_file) as f:
        for line in f:
            r = json.loads(line)
            by.setdefault(r["topic"], []).append(r)
    counts = {t: len(v) for t, v in by.items()}
    frames = []
    for dyn, vel, hist in zip(by["dynamic_bboxes"], by["velocity_visualizaton"], by["history_trajectories"]):
        frames.append({"t": vel["stamp"][0] if vel["stamp"] else vel["now"], "dyn": dyn["boxes"],
                       "hist": hist["length"]})
    return frames, counts


def evaluate(out_file, gt_file):
    with open(gt_file) as f:
        head, *gt = [json.loads(line) for line in f]
    frames, counts = load(out_file)
    tg = np.array([g["t"] for g in gt])
    res = {"pos": [], "vel": [], "boxes": 0, "fp": 0, "fp_static": 0, "seen": 0, "hit": 0}
    inside = [f for f in frames if tg[0] <= f["t"] <= tg[-1]]
    for f in inside:
        i = min(int(np.searchsorted(tg, f["t"], "right")) - 1, len(gt) - 2)
        a = (f["t"] - tg[i]) / (tg[i + 1] - tg[i])
        walkers = [{k: (1 - a) * p[k] + a * q[k] for k in p}
                   for p, q in zip(gt[i]["walkers"], gt[i + 1]["walkers"])]
        boxes = [{"c": [(lo + hi) / 2 for lo, hi in zip(b["lo"][:2], b["hi"][:2])], "v": b["v"]} for b in f["dyn"]]
        pairs = sorted((np.hypot(b["c"][0] - w["x"], b["c"][1] - w["y"]), j, k)
                       for j, b in enumerate(boxes) for k, w in enumerate(walkers))
        used_b, used_w = set(), set()
        for dist, j, k in pairs:
            if dist <= GATE and j not in used_b and k not in used_w:
                used_b.add(j)
                used_w.add(k)
                res["pos"].append(float(dist))
                res["vel"].append(float(np.hypot(boxes[j]["v"][0] - walkers[k]["vx"],
                                                 boxes[j]["v"][1] - walkers[k]["vy"])))
        res["boxes"] += len(boxes)
        for j, b in enumerate(boxes):
            if j not in used_b:
                res["fp"] += 1
                res["fp_static"] += any(abs(b["c"][0] - o[0]) < o[2] / 2 + 0.3 and abs(b["c"][1] - o[1]) < o[3] / 2 + 0.3
                                        for o in head["static"])
        for k, w in enumerate(walkers):
            if (f["t"] > tg[0] + 1 and 1.5 <= w["depth"] <= 4.0 and abs(w["bearing"]) <= 35
                    and w["visible"] >= 0.7 and np.hypot(w["vx"], w["vy"]) >= 0.15):
                res["seen"] += 1
                res["hit"] += k in used_w
    res["callbacks"] = len(inside) / ((tg[-1] - tg[0]) / 0.033)
    res["counts"] = counts
    res["longest_track"] = max((max(f["hist"], default=0) for f in inside), default=0)
    return res


def pool(results):
    total = {k: sum((r[k] for r in results), [] if k in ("pos", "vel") else 0)
             for k in ("pos", "vel", "boxes", "fp", "fp_static", "seen", "hit")}
    total["callbacks"] = min(r["callbacks"] for r in results)
    return total


def summary(r):
    return {"pos": float(np.mean(r["pos"])) if r["pos"] else None,
            "vel": float(np.mean(r["vel"])) if r["vel"] else None,
            "fp": r["fp"] / r["boxes"] if r["boxes"] else None,
            "recall": r["hit"] / r["seen"] if r["seen"] else None,
            "boxes": r["boxes"], "fp_boxes": r["fp"], "fp_on_static": r["fp_static"],
            "evaluable": r["seen"], "callbacks": r["callbacks"]}


def passed(s):
    return (None not in (s["pos"], s["vel"], s["fp"], s["recall"]) and s["pos"] <= LIMITS["pos"]
            and s["vel"] <= LIMITS["vel"] and s["fp"] <= LIMITS["fp"] and s["recall"] >= LIMITS["recall"])


def show(name, s):
    def num(x, scale=1.0):
        return "   -  " if x is None else "%6.3f" % (x * scale)
    print("[demo] %-6s pos %s m  vel %s m/s  false pos %s %% (%d/%d, %d on static objects)  recall %s %% of %d  callbacks %.2f"
          % (name, num(s["pos"]), num(s["vel"]), num(s["fp"], 100), s["fp_boxes"], s["boxes"], s["fp_on_static"],
             num(s["recall"], 100), s["evaluable"], s["callbacks"]))
