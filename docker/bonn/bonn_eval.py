"""Dynamic boxes on a Bonn sequence against the repository's own YOLO person boxes (a proxy, not truth).

bonn_eval.py SEQUENCE_DIR BAG.json OUT.jsonl PICTURE_DIR
"""
import json
import os
import sys

import cv2
import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
YOLO = os.path.join(ROOT, "scripts", "yolo_detector")
sys.path[:0] = [YOLO, os.path.join(ROOT, "docker", "demo")]
from metrics import load  # noqa: E402
from module.detector import Detector  # noqa: E402
from utils.tool import handle_preds  # noqa: E402

FX, FY, CX, CY = 542.822841, 542.576870, 315.593520, 237.756098


def persons(model, img):
    x = cv2.resize(img, (352, 352)).transpose(2, 0, 1)[None]
    with torch.no_grad():
        out = handle_preds(model(torch.from_numpy(x).float() / 255.0), "cpu", 0.65)
    h, w = img.shape[:2]
    return [[b[0] * w, b[1] * h, b[2] * w, b[3] * h] for b in (r.tolist() for r in out[0]) if int(b[5]) == 0]


def project(p, cam):
    c = cam[:3, :3].T @ (np.asarray(p) - cam[:3, 3])
    return (FX * c[0] / c[2] + CX, FY * c[1] / c[2] + CY, c[2]) if c[2] > 0.1 else None


def main():
    seq, meta_file, out_file, pic_dir = sys.argv[1:5]
    os.makedirs(pic_dir, exist_ok=True)
    with open(meta_file) as f:
        meta = json.load(f)
    cache = meta_file + ".persons.json"
    if not os.path.exists(cache):
        model = Detector(80, True)
        name = [n for n in os.listdir(os.path.join(YOLO, "weights")) if n.endswith(".pth")][0]
        model.load_state_dict(torch.load(os.path.join(YOLO, "weights", name), map_location="cpu"))
        model.eval()
        found = [persons(model, cv2.imread(os.path.join(seq, m["rgb"]))) if m["rgb"] else None for m in meta]
        with open(cache, "w") as f:
            json.dump(found, f)
    with open(cache) as f:
        found = json.load(f)
    frames, counts = load(out_file)
    times = np.array([m["t"] for m in meta])
    stat = dict.fromkeys(["boxes", "on_person", "boxes_with_person", "person_frames", "person_frames_hit"], 0)
    drawn, last = 0, -100
    for f in frames:
        i = int(np.searchsorted(times, f["t"], "right")) - 1
        if i < 0 or found[i] is None or f["t"] - times[i] > 0.2:
            continue
        cam, hit = np.array(meta[i]["camera"]), False
        spots = []
        for b in f["dyn"]:
            p = project([(lo + hi) / 2 for lo, hi in zip(b["lo"], b["hi"])], cam)
            on = p is not None and any(
                x0 - 0.05 * (x1 - x0) <= p[0] <= x1 + 0.05 * (x1 - x0) and
                y0 - 0.05 * (y1 - y0) <= p[1] <= y1 + 0.05 * (y1 - y0) for x0, y0, x1, y1 in found[i])
            spots.append(on)
            hit |= on
        stat["boxes"] += len(spots)
        stat["on_person"] += sum(spots)
        if found[i]:
            stat["boxes_with_person"] += len(spots)
            stat["person_frames"] += 1
            stat["person_frames_hit"] += hit
        if spots and drawn < 12 and i - last > len(meta) // 14:
            img = cv2.imread(os.path.join(seq, meta[i]["rgb"]))
            for x0, y0, x1, y1 in found[i]:
                cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), (0, 200, 0), 2)
            for b in f["dyn"]:
                pts = [project([x, y, z], cam) for x in (b["lo"][0], b["hi"][0])
                       for y in (b["lo"][1], b["hi"][1]) for z in (b["lo"][2], b["hi"][2])]
                if None in pts:
                    continue
                for m in range(8):
                    for n in (m ^ 1, m ^ 2, m ^ 4):
                        if n > m:
                            cv2.line(img, tuple(int(v) for v in pts[m][:2]), tuple(int(v) for v in pts[n][:2]), (255, 0, 0), 2)
            cv2.imwrite(os.path.join(pic_dir, "frame_%04d.png" % i), img)
            drawn, last = drawn + 1, i
    stat["messages"] = counts
    stat["sequence_seconds"] = float(times[-1] - times[0])
    print("[bonn]", json.dumps(stat))
    if stat["boxes_with_person"]:
        print("[bonn] dynamic boxes on a YOLO person: %.1f %%; frames with a YOLO person that have one: %.1f %%" % (
            100.0 * stat["on_person"] / stat["boxes_with_person"], 100.0 * stat["person_frames_hit"] / stat["person_frames"]))


if __name__ == "__main__":
    main()
