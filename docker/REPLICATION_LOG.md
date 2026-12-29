---
venue: RAL
year: 2024
repo: Zhefan-Xu__onboard_detector
url: https://github.com/Zhefan-Xu/onboard_detector
commit: 4b4be99
paper: "Onboard Dynamic-Object Detection and Tracking for Autonomous Robot Navigation With RGB-D Camera"
languages: C++, Python
ros: ROS 1 Noetic
upstream_docker: none
replication_files: CLAUDE.md, Dockerfile, docker/ (criterion.txt, entrypoint.sh, demo/, bonn/, timing/)
base_image: ros:noetic-ros-base-focal
gpu_required: "no"
data: "synthetic depth scenes (ours); downloaded Bonn RGB-D Dynamic person_tracking, 330 MB; the authors' bag on Box was not fetched (robots.txt)"
demo: "one 10 s synthetic depth scene (moving camera, 1 walker) through the unchanged node; position, velocity, false-positive and recall figures"
run_command: "docker build -t osrr/zhefan-xu__onboard_detector:demo . && docker run --rm --init --cpus=2 --memory=6g --network none osrr/zhefan-xu__onboard_detector:demo"
result: partial
result_detail: "builds and runs, but the main test FAILS its own criterion on our synthetic scenes: position 0.088 m and velocity 0.29 m/s within limits (paper 0.11, 0.23 on its own flights), false positives 16.9 % (limit 10) and recall 41 % (limit 50) not; the one-walker demo passes; Bonn: 28 of 29 dynamic boxes on the person, but only in 9 % of the frames; YOLO test image reproduced"
fixes: "ROS packages missing from package.xml added (tf2, tf2_geometry_msgs, gazebo_msgs, nav_msgs, pcl_conversions, visualization_msgs); headless runner instead of the RViz launch file"
image_size: 4.75 GB
build_minutes: 4
work_minutes: 142
date: "2026-12-29"
---

## Summary

The detector builds on Noetic and runs with its shipped parameters. The paper's numbers cannot be checked: the
OptiTrack flights are not released. On synthetic scenes of our own the errors of matched boxes are of the paper's
size, but **the main test fails the criterion written beforehand** (false positives and recall). The default demo
passes; it is an easier scene, with one walker, and does not stand for the full test.

## Repository

C++ ROS 1 node (U-depth detector, DBSCAN, association, Kalman filter, dynamic classification) and an optional Python
YOLO-MAD node with released weights. The authors' code is unchanged. Scenes, noise, walkers, metrics, the Bonn
converter and the timing harness are ours.

## Steps

1. Criterion written before the build (`docker/criterion.txt`) and never changed.
2. Two failed builds: `tf2/LinearMath/Quaternion.h` and `gazebo_msgs/ModelStates.h` not found; neither is declared in
   `package.xml`. Installed in the Dockerfile.
3. Our own mistakes, fixed before the scored runs: the recorder wrote from several threads without a lock; the Bonn
   converter took the wrong axis as vertical, and two depth images listed in `depth.txt` are not in the archive.
4. The scene generator hung on s2: whole random paths for several walkers almost never fit. After s1 and the demo scene
   had been scored, but before s2-s7 had run, the multi-walker scenes got a new path sampler, a larger area and a
   smaller minimum gap between walkers (0.75 m instead of 0.9 m). s1, s4, s7 and the demo were not altered.
   All scenes were then rerun in one go; the table is that run.
5. TUM RGB-D was planned for the real data, but its robots.txt refuses AI clients; Bonn RGB-D Dynamic was used instead.

## Result

Test 1, synthetic, YOLO off, replay at half speed, every callback seen (1.00), load about 2 on 8 threads:

| scene | camera, walkers | position m | velocity m/s | false positives | recall |
|---|---|---|---|---|---|
| s1 | fixed, 1 | 0.079 | 0.234 | 0.0 % (0/333) | 57 % |
| s2 | fixed, 2 | 0.075 | 0.307 | 2.4 % (7/287) | 32 % |
| s3 | fixed, 3 | 0.072 | 0.206 | 25.8 % (201/779) | 40 % |
| s4 | moving, 1 | 0.096 | 0.368 | 1.4 % (2/142) | 27 % |
| s5 | moving, 2 | 0.067 | 0.343 | 12.2 % (48/393) | 43 % |
| s6 | moving, 3 | 0.128 | 0.339 | 26.2 % (195/745) | 45 % |
| **pooled** | | **0.088** | **0.287** | **16.9 % (453/2679)** | **41 %** |
| limit | | 0.20 | 0.35 | 10 % | 50 % |
| paper, own flights | | 0.11 | 0.23 | 3.7 % | not given |

**FAIL** (two of four limits missed). s7 (moving camera, nobody walking): no dynamic box at all.
Position error counts only boxes within 0.60 m of a walker, so it cannot exceed 0.60 m.

Post-hoc, not part of the criterion (`posthoc.log`):
- The paper counts static obstacles reported as dynamic; our criterion counts every unmatched box. Only 30 of the 453
  lie on or near a static object (1.1 % of all boxes). About 80 % enclose two or more walkers. How often walkers come
  that close is a property of our scenes, and the smaller gap of step 4 may have raised it.
- Recall by camera depth: 95 % at 1.5-2 m, 59 % at 2-3 m, 0 % at 3-4 m (1616 instants); most missed walkers have no tracked
  box. Our depth noise (0.08 px disparity) may be the cause through the voxel filter; this was not tested.

Default demo, offline, non-root:

    [demo] ALL    pos  0.053 m  vel  0.207 m/s  false pos  0.408 % (1/245, 0 on static objects)  recall 96.277 % of 188  callbacks 1.00
    [demo] RESULT: PASS

Test 2, Bonn `person_tracking` (580 frames, one person; reference = the repository's YOLO, no truth):
- 28 of 29 dynamic boxes on the person (96.6 %, limit 70 %: met). Overlay pictures looked right.
- Only 9 % of the 309 outputs with a visible person have one. The person is tracked in 81 % of them, but the box is typically
  1.5 x 1.7 m wide and only 9 % of those boxes satisfy the shipped size rule (`constrain_size`).

Test 3, YOLO-MAD: the test image gives the same five boxes as the tracked `result.png` (28.5 ms, one forward pass).
With the node on Bonn it did not help: 25 of 27 boxes on the person, 8 % of the outputs.

Time per module, mean ms on 2 CPUs of this machine (load 1.7), scene s6 / Bonn, against the paper's NUC:
U-depth with its debug images 5.5 / 7.9 (3.4); DBSCAN with projection 2.3 / 2.7 (1.3); association 0.004 / 0.003 (0.03);
Kalman 0.11 / 0.20 (0.07); identification 0.17 / 0.22 (0.12). Different hardware and possibly different module limits.

## How to reproduce

    git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/Zhefan-Xu__onboard_detector.git
    cd Zhefan-Xu__onboard_detector
    docker build -t osrr/zhefan-xu__onboard_detector:demo .
    docker run --rm --init --cpus=2 --memory=6g --network none osrr/zhefan-xu__onboard_detector:demo

Full test (about 20 min; `<out>` must be writable by the user given):

    docker run --rm --init --cpus=2 --memory=6g --network none --user $(id -u):$(id -g) -e HOME=/tmp -e OUT=/out -v <out>:/out \
      osrr/zhefan-xu__onboard_detector:demo python3 /ws/src/onboard_detector/docker/demo/run_demo.py full

Authors' bag: download `multiple-objects.bag` with a browser from https://cmu.box.com/s/aiixv3p3pzufodsrcv8a2yqpiibu28ds
into `<data>`, then use the same command with `-v <data>:/data` and
`run_demo.py bag /data/multiple-objects.bag /ws/src/onboard_detector/cfg/detector_param.yaml authors`. It runs
`rosbag play --clock` and writes the boxes to `<out>/authors_out.jsonl`. Not tested here, as we do not have the bag.
Bonn: unpack `rgbd_bonn_person_tracking.zip` from the dataset page, then `docker/bonn/bonn_to_bag.py`, `run_demo.py bag`
and `docker/bonn/bonn_eval.py` (arguments in each file's header).

## Limitations / notes

- The paper's flights and truth are not released. The variants without ensemble or without feature association have no
  switch in the code and were not tested.
- Found by reading the code, not changed:
  - `getYolo3DBBox` starts each image row at column 0 instead of the box's left edge, so depth is read from the wrong place.
    Consistent with it, on Bonn the 3D box depth differs from the median depth in the 2D box by 0.43 m (median).
  - `pcClusterCenters_` and `pcClusterStds_` are appended to on every frame and never cleared, so the association reads
    the first frames' values and memory grows slowly.
  - `updatePoseHist` keeps at most 5 poses, but the classifier reads index 5, past the end.
  - `run_fake_detector.launch` names `fake_detector_param.yaml`; the file is `fake_detetor_param.yaml`.
- Review (main session): the pooled and per-scene figures of Test 1 were recomputed from the recorded boxes and the ground truth with separate code and are identical (0.0880 m, 0.287 m/s, 453/2679, 41.3 % of 4357). The Bonn figures and timings were not recomputed. Three of the listed code defects were confirmed in the source (image row start in `getYolo3DBBox`, cluster lists only appended to, pose history); the pose history also drops the oldest pose without storing the new one whenever it is full. Label: the criterion only sets an upper bound of `partial` and does not say what a failed Test 1 gives. `partial` was kept because the code runs, matched boxes meet both accuracy limits, and Tests 2 and 3 hold; the false-positive and recall limits are not met.
