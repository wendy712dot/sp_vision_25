#include <opencv2/opencv.hpp>
#include <Eigen/Geometry>
#include <yaml-cpp/yaml.h>

#include <chrono>
#include <iostream>
#include <string>

#include "tasks/auto_aim/yolo.hpp"
#include "tasks/auto_aim/solver.hpp"
#include "tasks/auto_aim/tracker.hpp"
#include "tools/img_tools.hpp"
#include "tools/logger.hpp"
#include "io/usbcamera/usbcamera.hpp"

// =====================================================
// 姿态输入
// 当前使用固定姿态，以后在这里接入 IMU
// =====================================================

using Timestamp = std::chrono::steady_clock::time_point;

Eigen::Quaterniond get_pose(Timestamp timestamp)
{
    (void)timestamp;

    // 固定相机测试
    return Eigen::Quaterniond::Identity();

    // 以后改为：
    // return imu.get_pose(timestamp);
}


// =====================================================
// 主程序
// =====================================================

int main(int argc, char** argv)
{
    const std::string device =
        argc > 1 ? argv[1] : "video10";

    const std::string config_path =
        "configs/orbbec_predict.yaml";

    // 读取配置
    auto config = YAML::LoadFile(config_path);

    bool show_camera =
        config["show_camera"].as<bool>(true);

    bool show_detection =
        config["show_detection"].as<bool>(false);

    bool show_prediction =
        config["show_prediction"].as<bool>(true);

    int print_interval =
        config["print_interval_frames"].as<int>(15);

    if (print_interval < 1)
        print_interval = 1;

    // =================================================
    // 1. 相机
    // =================================================


    io::USBCamera camera(device, config_path);

    // cv::VideoCapture cap(device, cv::CAP_V4L2);

    // if (!cap.isOpened())
    // {
    //     std::cerr << "Cannot open camera!" << std::endl;
    //     return -1;
    // }

    // cap.set(
    //     cv::CAP_PROP_FOURCC,
    //     cv::VideoWriter::fourcc('M', 'J', 'P', 'G')
    // );

    // cap.set(cv::CAP_PROP_FRAME_WIDTH, 1280);
    // cap.set(cv::CAP_PROP_FRAME_HEIGHT, 720);
    // cap.set(cv::CAP_PROP_FPS, 30);

    // =================================================
    // 2. 原仓库算法初始化
    // =================================================

    auto_aim::YOLO yolo(config_path, show_detection);

    auto_aim::Solver solver(config_path);

    auto_aim::Tracker tracker(config_path, solver);

    tools::logger()->info(
        "Orbbec YOLO + Tracker initialized"
    );

    // =================================================
    // 3. 主循环
    // =================================================

    cv::Mat img;
    int frame_count = 0;

    while (true)
    {
        // ---------------------------------------------
        // 图像输入（Gemini 335 适配部分）
        // ---------------------------------------------

        std::chrono::steady_clock::time_point timestamp;

        camera.read(img, timestamp);

        if (img.empty())
        {
            tools::logger()->warn("Received empty camera frame");
            continue;
        }

        // ---------------------------------------------
        // 姿态输入（未来 IMU 接入位置）
        // ---------------------------------------------

        auto q = get_pose(timestamp);

        solver.set_R_gimbal2world(q);

        // ---------------------------------------------
        // 原仓库核心算法
        // ---------------------------------------------

        auto armors = yolo.detect(img, frame_count);

        // 保存原始检测结果，用于绘图
        auto detected_armors = armors;

        auto targets = tracker.track(armors, timestamp);

        // ---------------------------------------------
        // 预测结果可视化
        // ---------------------------------------------

        if (show_prediction)
        {
            cv::Mat drawing = img.clone();

            // 实际检测：绿色
            for (const auto& armor : detected_armors)
            {
                tools::draw_points(
                    drawing,
                    armor.points,
                    {0, 255, 0}
                );
            }

            // 整车预测：橙色
            for (const auto& target : targets)
            {
                auto armor_xyza_list =
                    target.armor_xyza_list();

                for (const auto& xyza : armor_xyza_list)
                {
                    auto image_points =
                        solver.reproject_armor(
                            xyza.head(3),
                            xyza[3],
                            target.armor_type,
                            target.name
                        );

                    tools::draw_points(
                        drawing,
                        image_points,
                        {0, 165, 255}
                    );
                }
            }

            // 状态信息
            tools::draw_text(
                drawing,
                "Tracker: " + tracker.state(),
                {20, 35},
                {255, 255, 255},
                0.7
            );

            int predicted_count = 0;

            for (const auto& target : targets)
            {
                predicted_count +=
                    static_cast<int>(
                        target.armor_xyza_list().size()
                    );
            }

            tools::draw_text(
                drawing,
                cv::format(
                    "Detected: %zu  Predicted: %d",
                    detected_armors.size(),
                    predicted_count
                ),
                {20, 65},
                {255, 255, 255},
                0.7
            );

            cv::imshow("Armor Prediction", drawing);
        }

        // ---------------------------------------------
        // 原始相机窗口
        // ---------------------------------------------

        if (show_camera)
        {
            cv::imshow("Gemini 335 RGB", img);
        }

        // YOLO 检测窗口由 show_detection 控制

        // ---------------------------------------------
        // 使用原仓库日志系统
        // ---------------------------------------------

        if (frame_count % print_interval == 0)
        {
            tools::logger()->info(
                "Frame: {}, Detected: {}, Tracker: {}",
                frame_count,
                detected_armors.size(),
                tracker.state()
            );

            if (!targets.empty())
            {
                const auto& target = targets.front();
                const auto x = target.ekf_x();

                tools::logger()->info(
                    "Center: ({:.3f}, {:.3f}, {:.3f}), "
                    "Yaw: {:.3f}, Radius: {:.3f}, Armors: {}",
                    x[0], x[2], x[4],
                    x[6], x[8],
                    target.armor_xyza_list().size()
                );
            }
        }

        // ---------------------------------------------
        // 退出控制
        // ---------------------------------------------

        if (show_camera || show_detection || show_prediction)
        {
            int key = cv::waitKey(1);

            if (key == 'q' || key == 27)
                break;
        }

        frame_count++;
    }

    // cap.release();
    cv::destroyAllWindows();

    return 0;
}