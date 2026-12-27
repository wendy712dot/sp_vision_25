#include <opencv2/opencv.hpp>
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <yaml-cpp/yaml.h>

#include <chrono>
#include <cmath>
#include <exception>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "tasks/auto_aim/yolo.hpp"
#include "tasks/auto_aim/solver.hpp"
#include "tasks/auto_aim/tracker.hpp"
#include "tasks/auto_aim/target.hpp"

// =====================================================
// 1. 姿态数据接口
//
// 当前使用固定姿态。
// 将来接入 IMU 时，可以替换 PoseProvider 的实现。
// =====================================================

using Timestamp = std::chrono::steady_clock::time_point;

struct PoseSample
{
    Eigen::Quaterniond q;
    bool valid = false;
};

class PoseProvider
{
public:
    virtual ~PoseProvider() = default;

    virtual PoseSample getPose(Timestamp timestamp) = 0;
};

class FixedPoseProvider : public PoseProvider
{
public:
    PoseSample getPose(Timestamp) override
    {
        return {
            Eigen::Quaterniond::Identity(),
            true
        };
    }
};

// =====================================================
// 2. 绘制四角点
// =====================================================

void drawArmor(
    cv::Mat& image,
    const std::vector<cv::Point2f>& points,
    const cv::Scalar& color,
    int thickness = 2)
{
    if (points.size() != 4)
        return;

    // 防止无效预测坐标造成绘制异常
    for (const auto& p : points)
    {
        if (!std::isfinite(p.x) ||
            !std::isfinite(p.y) ||
            std::abs(p.x) > 100000 ||
            std::abs(p.y) > 100000)
        {
            return;
        }
    }

    for (int i = 0; i < 4; i++)
    {
        cv::line(
            image,
            points[i],
            points[(i + 1) % 4],
            color,
            thickness
        );
    }

    for (const auto& p : points)
    {
        cv::circle(
            image,
            p,
            3,
            color,
            -1
        );
    }
}

// =====================================================
// 3. 主程序
// =====================================================

int main(int argc, char** argv)
{
    std::string device = "/dev/video10";

    if (argc > 1)
        device = argv[1];

    const std::string config_path =
        "configs/orbbec_predict.yaml";

    try
    {
        // ---------------------------------------------
        // 读取配置
        // ---------------------------------------------

        YAML::Node config = YAML::LoadFile(config_path);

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

        // ---------------------------------------------
        // 打开 Gemini 335
        // ---------------------------------------------

        cv::VideoCapture cap(device, cv::CAP_V4L2);

        if (!cap.isOpened())
        {
            std::cerr
                << "Cannot open camera: "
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

        // ---------------------------------------------
        // 初始化原仓库算法
        // ---------------------------------------------

        auto_aim::YOLO yolo(
            config_path,
            show_detection
        );

        auto_aim::Solver solver(config_path);

        auto_aim::Tracker tracker(
            config_path,
            solver
        );

        // 当前使用固定姿态
        std::unique_ptr<PoseProvider> pose_provider =
            std::make_unique<FixedPoseProvider>();

        std::cout
            << "YOLO + Solver + Tracker initialized!"
            << std::endl;

        // ---------------------------------------------
        // 主循环
        // ---------------------------------------------

        cv::Mat frame;

        int frame_count = 0;

        while (true)
        {
            // 读取图像
            if (!cap.read(frame) || frame.empty())
            {
                std::cerr << "Camera read failed!"
                          << std::endl;
                break;
            }

            // 图像采集完成时刻
            // 当前使用主机时间戳作为近似值
            Timestamp timestamp =
                std::chrono::steady_clock::now();

            frame_count++;

            auto process_start =
                std::chrono::steady_clock::now();

            // =========================================
            // 4. 获取姿态
            // =========================================

            PoseSample pose =
                pose_provider->getPose(timestamp);

            if (!pose.valid)
            {
                std::cerr << "Invalid pose sample!"
                          << std::endl;
                break;
            }

            solver.set_R_gimbal2world(pose.q);

            // =========================================
            // 5. YOLO 检测
            // =========================================

            auto armors = yolo.detect(
                frame,
                frame_count
            );

            // 保存实际检测结果，供可视化使用
            auto detected_armors = armors;

            cv::Mat drawing = frame.clone();

            // =========================================
            // 6. Tracker + EKF
            //
            // 注意：
            // tracker.track() 内部已经调用 Solver。
            // 因此这里不需要再手动 solve()。
            // =========================================

            auto targets = tracker.track(
                armors,
                timestamp
            );

            // =========================================
            // 7. 绘制 YOLO 实际检测结果
            // =========================================

            if (show_prediction)
            {
                for (const auto& armor : detected_armors)
                {
                    drawArmor(
                        drawing,
                        armor.points,
                        cv::Scalar(0, 255, 0),
                        2
                    );
                }
            }

            // =========================================
            // 8. 四装甲板预测
            // =========================================

            int predicted_count = 0;

            if (!targets.empty())
            {
                const auto& target = targets.front();

                // 获取预测装甲板列表
                auto predicted_armors =
                    target.armor_xyza_list();

                predicted_count =
                    static_cast<int>(predicted_armors.size());

                // 获取 EKF 状态
                Eigen::VectorXd state = target.ekf_x();

                // 输出整车状态
                if (frame_count % print_interval == 0)
                {
                    std::cout
                        << std::fixed
                        << std::setprecision(3)
                        << "\nFrame: " << frame_count
                        << " | Tracker: " << tracker.state()
                        << "\nCenter: ("
                        << state[0] << ", "
                        << state[2] << ", "
                        << state[4] << ")"
                        << "\nYaw: " << state[6]
                        << " rad"
                        << "\nRadius: " << state[8]
                        << " m"
                        << "\nArmor count: "
                        << predicted_count
                        << std::endl;
                }

                // =====================================
                // 9. 将预测结果投影回图像
                // =====================================

                for (int i = 0; i < predicted_count; i++)
                {
                    const Eigen::Vector4d& xyza =
                        predicted_armors[i];

                    // xyza:
                    // [x, y, z, yaw]
                    //
                    // 坐标属于原仓库世界坐标系

                    auto image_points =
                        solver.reproject_armor(
                            xyza.head<3>(),
                            xyza[3],
                            target.armor_type,
                            target.name
                        );

                    if (show_prediction)
                    {
                        // 橙色：模型预测结果
                        drawArmor(
                            drawing,
                            image_points,
                            cv::Scalar(0, 165, 255),
                            2
                        );

                        if (image_points.size() == 4)
                        {
                            cv::Point2f center(0, 0);

                            for (const auto& p : image_points)
                                center += p;

                            center *= 0.25f;

                            if (std::isfinite(center.x) &&
                                std::isfinite(center.y) &&
                                center.x >= 0 &&
                                center.x < drawing.cols &&
                                center.y >= 0 &&
                                center.y < drawing.rows)
                            {
                                cv::putText(
                                    drawing,
                                    "P" + std::to_string(i),
                                    center,
                                    cv::FONT_HERSHEY_SIMPLEX,
                                    0.6,
                                    cv::Scalar(0, 165, 255),
                                    2
                                );
                            }
                        }
                    }
                }
            }

            // =========================================
            // 10. FPS 与状态信息
            // =========================================

            auto process_end =
                std::chrono::steady_clock::now();

            double dt =
                std::chrono::duration<double>(
                    process_end - process_start
                ).count();

            double fps = dt > 0 ? 1.0 / dt : 0;

            // 在预测画面上绘制信息
            if (show_prediction)
            {
                cv::putText(
                    drawing,
                    cv::format("FPS: %.1f", fps),
                    cv::Point(20, 35),
                    cv::FONT_HERSHEY_SIMPLEX,
                    0.7,
                    cv::Scalar(255, 255, 255),
                    2
                );

                cv::putText(
                    drawing,
                    "Tracker: " + tracker.state(),
                    cv::Point(20, 65),
                    cv::FONT_HERSHEY_SIMPLEX,
                    0.7,
                    cv::Scalar(255, 255, 255),
                    2
                );

                cv::putText(
                    drawing,
                    cv::format(
                        "Detected: %zu  Predicted: %d",
                        detected_armors.size(),
                        predicted_count
                    ),
                    cv::Point(20, 95),
                    cv::FONT_HERSHEY_SIMPLEX,
                    0.7,
                    cv::Scalar(255, 255, 255),
                    2
                );
            }

            // =========================================
            // 11. 独立控制三个窗口
            // =========================================

            // 窗口1：原始相机画面
            if (show_camera)
            {
                cv::imshow(
                    "Gemini 335 RGB",
                    frame
                );
            }

            // 窗口2：YOLO 检测结果
            // 由 YOLO 构造函数中的 show_detection 控制

            // 窗口3：四装甲板预测结果
            if (show_prediction)
            {
                cv::imshow(
                    "Armor Prediction",
                    drawing
                );
            }

            // =========================================
            // 12. 键盘退出
            // =========================================

            if (show_camera || show_detection || show_prediction)
            {
                int key = cv::waitKey(1);

                if (key == 'q' || key == 27)
                {
                    break;
                }
            }

            // 没有目标时降低终端输出频率
            if (targets.empty() &&
                frame_count % print_interval == 0)
            {
                std::cout
                    << "Frame: " << frame_count
                    << " | Detected: "
                    << detected_armors.size()
                    << " | Tracker: "
                    << tracker.state()
                    << std::endl;
            }
        }

        cap.release();
        cv::destroyAllWindows();
    }
    catch (const std::exception& e)
    {
        std::cerr
            << "Program error: "
            << e.what()
            << std::endl;

        return -1;
    }

    return 0;
}