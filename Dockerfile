# Onboard dynamic-object detection and tracking (RA-L 2024), ROS 1 Noetic, CPU only.
#
#   docker build -t osrr/zhefan-xu__onboard_detector:demo .
#   docker run --rm --init --cpus=2 --memory=6g --network none osrr/zhefan-xu__onboard_detector:demo
#
# The default command makes a small synthetic depth scene, plays it through the
# unchanged detector node and prints the errors and "[demo] RESULT: PASS|FAIL".
# Other modes: see CLAUDE.md, section Docker.
FROM ros:noetic-ros-base-focal

RUN apt-get update && apt-get install -y --no-install-recommends \
      libpcl-dev python3-numpy python3-opencv python3-pip python3-yaml \
      ros-noetic-cv-bridge ros-noetic-image-transport ros-noetic-message-filters \
      ros-noetic-pcl-conversions ros-noetic-tf2 ros-noetic-tf2-geometry-msgs ros-noetic-gazebo-msgs ros-noetic-nav-msgs \
      ros-noetic-vision-msgs ros-noetic-visualization-msgs \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3 /usr/local/bin/python

# CPU PyTorch of the Python 3.8 era, for the optional YOLO-MAD detector
RUN pip3 install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
      torch==1.13.1+cpu torchvision==0.14.1+cpu

COPY . /ws/src/onboard_detector
RUN mv /ws/src/onboard_detector/docker/timing /ws/src/osrr_timing \
    && cd /ws && . /opt/ros/noetic/setup.sh && catkin_make -j2 -DCMAKE_BUILD_TYPE=Release

RUN useradd --create-home --uid 1000 osrr
USER osrr
ENV ROS_MASTER_URI=http://localhost:11311 ROS_IP=127.0.0.1 PYTHONUNBUFFERED=1
ENTRYPOINT ["/ws/src/onboard_detector/docker/entrypoint.sh"]
CMD ["python3", "/ws/src/onboard_detector/docker/demo/run_demo.py", "demo"]
