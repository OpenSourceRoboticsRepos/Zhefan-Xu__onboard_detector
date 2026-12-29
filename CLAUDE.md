# CLAUDE.md

## What this is
ROS 1 (Melodic/Noetic) C++ node that finds, tracks and classifies moving obstacles in depth images with known
camera pose (RA-L 2024, arXiv 2303.00132). An optional Python node adds YOLO-MAD person boxes.

## Architecture
- `src/detector_node.cpp`: node; everything is in `include/onboard_detector/dynamicDetector.cpp`.
  Timers every `time_difference` s: detection (DBSCAN, U-depth, YOLO to 3D, ensemble filter), tracking
  (feature association, Kalman filter), classification (point votes, velocity, size rule), visualization.
- `uvDetector.cpp` U-depth detector, `dbscan.cpp`, `kalmanFilter.cpp`; `fakeDetector.cpp` is for Gazebo.
- `scripts/yolo_detector/`: ShuffleNetV2 detector with released weights (`test.py` runs one image).
- `cfg/detector_param.yaml`: camera, topics, thresholds. Output: `/onboard_detector/dynamic_bboxes` and others (MarkerArray).

## Build and run natively
`catkin_make`, then `roslaunch onboard_detector run_detector.launch` (opens RViz) and `rosbag play`.
Not declared in package.xml: tf2, tf2_geometry_msgs, gazebo_msgs, nav_msgs, pcl_conversions, visualization_msgs.

## Docker (replication files: Dockerfile, docker/)
    docker build -t osrr/zhefan-xu__onboard_detector:demo .
    docker run --rm --init --cpus=2 --memory=6g --network none osrr/zhefan-xu__onboard_detector:demo
The default is one small synthetic scene of ours, judged with the limits of `docker/criterion.txt`.
With `-e OUT=/out -v <folder>:/out`, `python3 /ws/src/onboard_detector/docker/demo/run_demo.py`:
- `full`: the seven scenes of the criterion (about 20 min, 2.6 GB of bags). It ends with FAIL, see the log.
- `bag FILE.bag CFG.yaml TAG [yolo]`: any bag, boxes saved as JSON lines, no truth.
`docker/bonn/` converts and checks a Bonn RGB-D Dynamic sequence; `docker/timing/` times each module.
