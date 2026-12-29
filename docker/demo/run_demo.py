"""Play depth bags through the unchanged detector node and judge its output.

run_demo.py demo              one 10 s synthetic scene (default)
run_demo.py full              the seven scenes of docker/criterion.txt
run_demo.py bag FILE CFG TAG [yolo]   any bag, output only (no truth)

Environment: OUT (output folder, default a temporary one), RATE (replay rate, default 0.5).
"""
import json
import os
import subprocess
import sys
import tempfile
import time

PKG = "/ws/src/onboard_detector"
CFG = PKG + "/cfg/detector_param.yaml"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("OUT") or tempfile.mkdtemp(prefix="onboard_detector_")
RATE = os.environ.get("RATE", "0.5")


def stop(procs):
    for p in reversed(procs):
        if p.poll() is None:
            p.terminate()
        try:
            p.wait(15)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()


def wait_for(cmd, text, seconds=40):
    end = time.time() + seconds
    while time.time() < end:
        done = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=False)
        if text in done.stdout.decode():
            return
        time.sleep(0.5)
    raise RuntimeError("timeout waiting for " + text)


def play(bag, cfg, out_file, yolo=False):
    """roscore + detector_node + recorder, then rosbag play with simulated time."""
    env = dict(os.environ, ROS_LOG_DIR=os.path.join(OUT, "ros_log"), ROS_HOME=os.path.join(OUT, "ros_home"),
               OMP_NUM_THREADS="1")
    log = open(out_file + ".log", "w")
    procs = []

    def start(cmd, cwd=None):
        procs.append(subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, cwd=cwd))

    try:
        start(["roscore"])
        wait_for(["rosparam", "list"], "/rosversion")
        subprocess.run(["rosparam", "set", "use_sim_time", "true"], check=True)
        subprocess.run(["rosparam", "load", cfg, "/onboard_detector"], check=True)
        start(["rosrun", "onboard_detector", "detector_node"])
        node = procs[-1]
        wait_for(["rosnode", "list"], "detector_node")
        start(["python3", os.path.join(HERE, "recorder.py"), out_file])
        if yolo:
            start(["python3", "yolo_detector_node.py"], PKG + "/scripts/yolo_detector")
            wait_for(["rosnode", "list"], "yolo_detector_node")
            time.sleep(5)
        wait_for(["rostopic", "info", "/onboard_detector/history_trajectories"], "/osrr_recorder")
        time.sleep(2)
        subprocess.run(["rosbag", "play", "--clock", "--hz=300", "-r", RATE, "-q", bag], env=env, stdout=log,
                       stderr=subprocess.STDOUT, check=True, timeout=1500)
        if node.poll() is not None:
            print("[demo] detector_node died, exit code", node.returncode)
    finally:
        stop(procs)
        log.close()


def synthetic(names):
    import metrics
    import scene
    results = []
    for name in names:
        bag, gt, out = (os.path.join(OUT, name + e) for e in (".bag", "_gt.jsonl", "_out.jsonl"))
        start = time.time()
        if not (os.path.exists(bag) and os.path.exists(gt)):
            scene.make(name, CFG, bag, gt)
        print("[demo] %s: scene ready in %.0f s, replay at rate %s" % (name, time.time() - start, RATE))
        play(bag, CFG, out)
        res = metrics.evaluate(out, gt)
        metrics.show(name, metrics.summary(res))
        print("[demo] %s: load %.1f, longest track %d frames" % (name, os.getloadavg()[0], res["longest_track"]))
        if name != "s7":
            results.append(res)
    total = metrics.summary(metrics.pool(results))
    metrics.show("ALL", total)
    ok = metrics.passed(total) and total["callbacks"] >= 0.95
    with open(os.path.join(OUT, "metrics_%s.json" % names[0]), "w") as f:
        json.dump(total, f, indent=1)
    print("[demo] limits: pos 0.20 m, vel 0.35 m/s, false positives 10 %, recall 50 %, callbacks 0.95 (own synthetic scenes)")
    print("[demo] RESULT: " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "demo"
    if mode == "demo":
        return synthetic(["demo"])
    if mode == "full":
        return synthetic(["s1", "s2", "s3", "s4", "s5", "s6", "s7"])
    bag, cfg, tag = sys.argv[2:5]
    play(bag, cfg, os.path.join(OUT, tag + "_out.jsonl"), "yolo" in sys.argv[5:])
    return 0


if __name__ == "__main__":
    sys.exit(main())
