"""Bonn RGB-D Dynamic sequence folder -> rosbag with the topics the detector expects.

bonn_to_bag.py SEQUENCE_DIR OUT.bag OUT.yaml
World frame of the bag: the floor is z = 0. The pose topic carries the camera's optical pose,
so body_to_camera is the identity in the written copy of the parameters.
"""
import json
import os
import sys

import cv2
import numpy as np
import rosbag
import rospy
import yaml
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "demo"))
from scene import quat  # noqa: E402

K = [542.822841, 542.576870, 315.593520, 237.756098]
T_M = np.array([[1.0157, 0.1828, -0.2389, 0.0113], [0.0009, -0.8431, -0.6413, -0.0098],
                [-0.3009, 0.6147, -0.8085, 0.0111], [0, 0, 0, 1.0]])
# The motion-capture world has y up; the detector wants z up
Z_UP = np.array([[1.0, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
T_ROS = np.array([[-1.0, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])


def table(path):
    with open(path) as f:
        return [line.split() for line in f if line.strip() and not line.startswith("#")]


def pose_matrix(v):
    x, y, z, w = np.array(v[3:]) / np.linalg.norm(v[3:])
    m = np.eye(4)
    m[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    m[:3, 3] = v[:3]
    return m


def rigid(m):
    u, _, vt = np.linalg.svd(m[:3, :3])
    out = m.copy()
    out[:3, :3] = u @ vt
    return out


def cloud(depth_mm, pose, step=12):
    v, u = np.mgrid[0:480:step, 0:640:step]
    z = depth_mm[::step, ::step] / 1000.0
    ok = (z > 0.5) & (z < 5)
    p = np.stack([(u - K[2]) / K[0] * z, (v - K[3]) / K[1] * z, z], -1)[ok]
    return p @ pose[:3, :3].T + pose[:3, 3]


def floor(points, rng):
    """Most supported nearly horizontal plane, preferring support with nothing below it."""
    best = (-np.inf, None, None)
    for _ in range(3000):
        a, b, c = points[rng.integers(0, len(points), 3)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-3:
            continue
        n /= np.linalg.norm(n)
        n = n if n[2] > 0 else -n
        if n[2] < 0.85:
            continue
        s = (points - a) @ n
        score = (np.abs(s) < 0.03).sum() - 3 * (s < -0.08).sum()
        if score > best[0]:
            best = (score, n, a)
    _, n, a = best
    near = points[np.abs((points - a) @ n) < 0.03]
    centre = near.mean(0)
    n2 = np.linalg.svd(near - centre, full_matrices=False)[2][2]
    return (n2 if n2[2] > 0 else -n2), centre, len(near) / len(points)


def main():
    seq, bag_file, yaml_file = sys.argv[1:4]
    gt = table(os.path.join(seq, "groundtruth.txt"))
    tg = np.array([float(r[0]) for r in gt])
    rgb = table(os.path.join(seq, "rgb.txt"))
    tr = np.array([float(r[0]) for r in rgb])
    frames = []
    for t, name in table(os.path.join(seq, "depth.txt")):
        t = float(t)
        i, j = int(np.argmin(np.abs(tg - t))), int(np.argmin(np.abs(tr - t)))
        # two depth images of depth.txt are not in the published archive
        if abs(tg[i] - t) > 0.05 or not os.path.exists(os.path.join(seq, name)):
            continue
        cam = Z_UP @ np.linalg.inv(T_ROS) @ pose_matrix([float(x) for x in gt[i][1:8]]) @ T_ROS @ T_M
        frames.append((t, name, rigid(cam), rgb[j][1] if abs(tr[j] - t) < 0.03 else None))

    def depth_mm(name):
        return (cv2.imread(os.path.join(seq, name), cv2.IMREAD_UNCHANGED) / 5.0).round().astype(np.uint16)

    points = np.concatenate([cloud(depth_mm(f[1]), f[2]) for f in frames[::max(1, len(frames) // 25)]])
    n, centre, share = floor(points, np.random.default_rng(0))
    axis, c = np.cross(n, [0, 0, 1]), n[2]
    skew = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    level = np.eye(4)
    level[:3, :3] = np.eye(3) + skew + skew @ skew / (1 + c)
    level[2, 3] = -(level[:3, :3] @ centre)[2]
    print("frames %d, floor tilt %.2f deg, floor share %.2f" % (len(frames), np.degrees(np.arccos(c)), share))

    meta = []
    with rosbag.Bag(bag_file, "w") as bag:
        for t, name, cam, colour in frames:
            cam = level @ cam
            stamp = rospy.Time.from_sec(t)
            pose = PoseStamped()
            pose.header.stamp, pose.header.frame_id = stamp, "map"
            p, q = pose.pose.position, pose.pose.orientation
            p.x, p.y, p.z = cam[:3, 3]
            q.x, q.y, q.z, q.w = quat(cam[:3, :3])
            bag.write("/mavros/local_position/pose", pose, stamp)
            data = depth_mm(name)
            pics = [("/camera/depth/image_rect_raw", "16UC1", data, 2)]
            pics.append(("/camera/aligned_depth_to_color/image_raw", "16UC1", data, 2))
            if colour:
                pics.append(("/camera/color/image_raw", "bgr8", cv2.imread(os.path.join(seq, colour)), 3))
            for topic, enc, arr, size in pics:
                msg = Image(height=480, width=640, encoding=enc, step=640 * size, data=arr.tobytes())
                msg.header.stamp, msg.header.frame_id = stamp, "camera"
                bag.write(topic, msg, stamp)
            meta.append({"t": t, "rgb": colour, "depth": name, "camera": cam.tolist()})
    with open(bag_file + ".json", "w") as f:
        json.dump(meta, f)
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "..", "..", "cfg", "detector_param.yaml")) as f:
        cfg = yaml.safe_load(f)
    eye = np.eye(4).ravel().tolist()
    cfg.update(depth_intrinsics=K, color_intrinsics=K, body_to_camera=eye, body_to_camera_color=eye)
    with open(yaml_file, "w") as f:
        yaml.safe_dump(cfg, f)


if __name__ == "__main__":
    main()
