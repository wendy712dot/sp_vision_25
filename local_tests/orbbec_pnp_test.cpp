#include <opencv2/opencv.hpp>
#include <Eigen/Dense>

#include <chrono>
#include <cmath>
#include <exception>
#include <iomanip>
#include <iostream>
#include <string>

#include <yaml-cpp/yaml.h>

#include "tasks/auto_aim/yolo.hpp"
#include "tasks/auto_aim/solver.hpp"

int main(int argc, char** argv)
{
    // ============================================
    // 1. 基本配置
    // ============================================

    std::string device = "/dev/video10";

    if (argc > 1)
    {
        device = argv[1];
    }

    std::string config_path = "configs/orbbec_pnp.yaml";

    // 读取窗口显示选项
    auto config = YAML::LoadFile(config_path);

    bool show_camera =
        config["show_camera"].as<bool>(true);

    bool show_detection =
        config["show_detection"].as<bool>(false);

    // ============================================
    // 2. 打开 Gemini 335
    // ============================================

    cv::VideoCapture cap(device, cv::CAP_V4L2);

    if (!cap.isOpened())
    {
        std::cerr << "Failed to open camera: "
                  << device << std::endl;

        return -1;
    }

    cap.set(
        cv::CAP_PROP_FOURCC,
        cv::VideoWriter::fourcc('M', 'J', 'P', 'G')
    );

    cap.set(cv::CAP_PROP_FRAME_WIDTH, 1280);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, 720);
    cap.set(cv::CAP_PROP_FPS, 30);

    std::cout << "Camera opened: "
              << device << std::endl;

    std::cout << "Resolution: "
              << cap.get(cv::CAP_PROP_FRAME_WIDTH)
              << " x "
              << cap.get(cv::CAP_PROP_FRAME_HEIGHT)
              << std::endl;

    // ============================================
    // 3. 初始化 YOLO 和 Solver
    // ============================================

    try
    {
        auto_aim::YOLO yolo(config_path, show_detection);

        auto_aim::Solver solver(config_path);

        // 临时固定坐标系，无 IMU
        solver.set_R_gimbal2world(
            Eigen::Quaterniond::Identity()
        );

        std::cout
            << "YOLO and Solver initialized!"
            << std::endl;

        cv::Mat frame;

        int frame_count = 0;

        // ============================================
        // 4. 主循环
        // ============================================

        while (true)
        {
            if (!cap.read(frame) || frame.empty())
            {
                std::cerr << "Failed to read frame!"
                          << std::endl;
                break;
            }

            frame_count++;

            auto start =
                std::chrono::steady_clock::now();

            // ========================================
            // 5. YOLO 装甲板检测
            // ========================================

            auto armors = yolo.detect(
                frame,
                frame_count
            );

            if (armors.empty() && frame_count % 30 == 0)
            {
                std::cout
                    << "Frame: " << frame_count
                    << " | No armor detected"
                    << std::endl;
            }

            // 绘制在副本上，不修改原始图像
            cv::Mat drawing = frame.clone();

            // ========================================
            // 6. PnP 解算
            // ========================================

            for (auto& armor : armors)
            {
                // 装甲板必须有四个角点
                if (armor.points.size() != 4)
                {
                    continue;
                }

                try
                {
                    // 调用原仓库的 Solver
                    solver.solve(armor);
                }
                catch (const cv::Exception& e)
                {
                    std::cerr << "PnP failed: "
                              << e.what()
                              << std::endl;
                    continue;
                }

                // ====================================
                // 7. 转换回 OpenCV 相机坐标系
                // ====================================

                // 当前测试采用：
                // X_fixed = Z_camera
                // Y_fixed = -X_camera
                // Z_fixed = -Y_camera

                Eigen::Vector3d xyz_camera;

                xyz_camera.x() =
                    -armor.xyz_in_gimbal.y();

                xyz_camera.y() =
                    -armor.xyz_in_gimbal.z();

                xyz_camera.z() =
                    armor.xyz_in_gimbal.x();

                double x = xyz_camera.x();
                double y = xyz_camera.y();
                double z = xyz_camera.z();

                double distance = xyz_camera.norm();

                // 检查结果是否有效
                if (!std::isfinite(distance) ||
                    z <= 0)
                {
                    continue;
                }

                // ====================================
                // 8. 输出三维位置
                // ====================================

                std::cout
                    << std::fixed
                    << std::setprecision(3)
                    << "Armor: "
                    << auto_aim::ARMOR_NAMES.at(armor.name)
                    << " | X: " << x
                    << " | Y: " << y
                    << " | Z: " << z
                    << " | Distance: " << distance
                    << " m"
                    << std::endl;

                // ====================================
                // 9. 绘制装甲板角点
                // ====================================

                for (const auto& point : armor.points)
                {
                    cv::circle(
                        drawing,
                        point,
                        4,
                        cv::Scalar(0, 255, 0),
                        -1
                    );
                }

                // 连接四个角点
                for (int i = 0; i < 4; i++)
                {
                    cv::line(
                        drawing,
                        armor.points[i],
                        armor.points[(i + 1) % 4],
                        cv::Scalar(0, 255, 0),
                        2
                    );
                }

                // ====================================
                // 10. 绘制三维坐标信息
                // ====================================

                cv::Point text_position(
                    std::max(0, armor.box.x),
                    std::max(20, armor.box.y - 10)
                );

                std::string position_text =
                    cv::format(
                        "X:%.2f Y:%.2f Z:%.2f m",
                        x, y, z
                    );

                std::string distance_text =
                    cv::format(
                        "Distance: %.2f m",
                        distance
                    );

                cv::putText(
                    drawing,
                    position_text,
                    text_position,
                    cv::FONT_HERSHEY_SIMPLEX,
                    0.55,
                    cv::Scalar(0, 255, 255),
                    2
                );

                cv::putText(
                    drawing,
                    distance_text,
                    text_position + cv::Point(0, 25),
                    cv::FONT_HERSHEY_SIMPLEX,
                    0.55,
                    cv::Scalar(0, 255, 255),
                    2
                );
            }

            // ========================================
            // 11. FPS
            // ========================================

            auto end =
                std::chrono::steady_clock::now();

            double dt =
                std::chrono::duration<double>(
                    end - start
                ).count();

            double fps = (dt > 0) ? 1.0 / dt : 0.0;

            cv::putText(
                drawing,
                cv::format("FPS: %.1f", fps),
                cv::Point(20, 40),
                cv::FONT_HERSHEY_SIMPLEX,
                0.8,
                cv::Scalar(0, 255, 0),
                2
            );

            // ========================================
            // 12. 显示窗口
            // ========================================

            if (show_camera)
            {
                cv::imshow(
                    "Gemini 335 PnP",
                    drawing
                );
            }

            if (show_camera || show_detection)
            {
                int key = cv::waitKey(1);

                if (key == 'q' || key == 27)
                {
                    break;
                }
            }
        }
    }
    catch (const std::exception& e)
    {
        std::cerr << "Error: "
                  << e.what() << std::endl;

        cap.release();
        cv::destroyAllWindows();

        return -1;
    }

    // ============================================
    // 13. 释放资源
    // ============================================

    cap.release();
    cv::destroyAllWindows();

    return 0;
}