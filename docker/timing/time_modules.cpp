// Calls the detector's own stages one after another on the frames of a bag and times each.
// The class keeps them private; the define below opens them without touching its source.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <deque>
#include <functional>
#include <iostream>
#include <map>
#include <queue>
#include <sstream>
#include <string>
#include <vector>
#include <Eigen/Eigen>
#include <opencv2/opencv.hpp>
#include <cv_bridge/cv_bridge.h>
#include <image_transport/image_transport.h>
#include <message_filters/subscriber.h>
#include <message_filters/sync_policies/approximate_time.h>
#include <message_filters/synchronizer.h>
#include <pcl_conversions/pcl_conversions.h>
#include <ros/ros.h>
#include <rosbag/bag.h>
#include <rosbag/view.h>
#include <vision_msgs/Detection2DArray.h>
#include <visualization_msgs/MarkerArray.h>
#define private public
#include <onboard_detector/dynamicDetector.h>
#undef private

int main(int argc, char** argv) {
    ros::init(argc, argv, "time_modules");
    ros::NodeHandle nh;
    onboardDetector::dynamicDetector d(nh);  // reads /onboard_detector/*; its timers never run here
    std::map<std::string, std::vector<double>> ms;
    auto timed = [&](const std::string& name, const std::function<void()>& f) {
        auto a = std::chrono::steady_clock::now();
        f();
        ms[name].push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count());
    };
    rosbag::Bag bag(argv[1]);
    geometry_msgs::PoseStampedConstPtr pose;
    for (const rosbag::MessageInstance& m : rosbag::View(bag)) {
        if (auto p = m.instantiate<geometry_msgs::PoseStamped>()) pose = p;
        auto img = m.instantiate<sensor_msgs::Image>();
        if (!img || !pose || m.getTopic() != "/camera/depth/image_rect_raw") continue;
        d.depthPoseCB(img, pose);
        timed("1 DBSCAN detection (projection, voxels, clusters)", [&] { d.dbscanDetect(); });
        timed("2 U-depth detection (with its debug images)", [&] { d.uvDetect(); });
        timed("3 ensemble filter", [&] { d.filterBBoxes(); });
        d.newDetectFlag_ = true;
        std::vector<int> match;
        timed("4 feature-based association", [&] { d.boxAssociation(match); });
        timed("5 Kalman filter and history", [&] {
            if (match.size()) d.kalmanFilterAndUpdateHist(match);
            else { d.boxHist_.clear(); d.pcHist_.clear(); }
        });
        timed("6 dynamic identification", [&] { d.classificationCB(ros::TimerEvent()); });
    }
    for (auto& kv : ms) {
        std::vector<double>& v = kv.second;
        std::sort(v.begin(), v.end());
        double sum = 0;
        for (double x : v) sum += x;
        std::printf("[timing] %-52s mean %7.3f ms  median %7.3f  p95 %7.3f  n %zu\n", kv.first.c_str(), sum / v.size(),
                    v[v.size() / 2], v[v.size() * 95 / 100], v.size());
    }
    return 0;
}
