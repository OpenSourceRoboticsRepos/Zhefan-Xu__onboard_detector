"""Save every box the detector node publishes, one JSON line per message."""
import json
import re
import sys
import threading

import rospy
from visualization_msgs.msg import MarkerArray

TOPICS = ["dynamic_bboxes", "tracked_bboxes", "filtered_bboxes", "uv_bboxes", "dbscan_bboxes",
          "yolo_3d_bboxes", "velocity_visualizaton", "history_trajectories"]
NUMBER = re.compile(r"[-+]?\d+\.\d+")


def main():
    out = open(sys.argv[1], "w")
    counts = dict.fromkeys(TOPICS, 0)
    lock = threading.Lock()  # rospy runs one thread per topic

    def callback(msg, topic):
        rec = {"topic": topic, "k": counts[topic]}
        counts[topic] += 1
        if topic == "history_trajectories":
            rec["length"] = [len(m.points) // 2 + 1 for m in msg.markers]
        elif topic == "velocity_visualizaton":
            rec["stamp"] = [m.header.stamp.to_sec() for m in msg.markers[:1]]
        else:
            rec["boxes"] = []
            for m in msg.markers:
                lo = [min(getattr(p, a) for p in m.points) for a in "xyz"]
                hi = [max(getattr(p, a) for p in m.points) for a in "xyz"]
                rec["boxes"].append({"lo": lo, "hi": hi, "v": [float(n) for n in NUMBER.findall(m.text)]})
        rec["now"] = rospy.Time.now().to_sec()
        with lock:
            out.write(json.dumps(rec) + "\n")

    rospy.init_node("osrr_recorder")
    subs = [rospy.Subscriber("/onboard_detector/" + t, MarkerArray, callback, t, queue_size=1000) for t in TOPICS]
    rospy.spin()
    for s in subs:
        s.unregister()
    out.close()


if __name__ == "__main__":
    main()
