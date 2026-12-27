#include <opencv2/opencv.hpp>

#include <chrono>
#include <iostream>
#include <string>
#include <yaml-cpp/yaml.h>

#include "tasks/auto_aim/yolo.hpp"

int main(int argc, char** argv)
{
    // ===================================
    // 1. 设置相机设备
    // ===================================

    std::string device = "/dev/video10";

    if (argc > 1)
    {
        device = argv[1];
    }

    // ===================================
    // 2. 打开 Gemini 335 RGB 相机
    // ===================================

    cv::VideoCapture cap(device, cv::CAP_V4L2);

    if (!cap.isOpened())
    {
        std::cerr << "Failed to open camera: "
                  << device << std::endl;

        return -1;
    }

    // 设置 MJPEG 格式
    cap.set(
        cv::CAP_PROP_FOURCC,
        cv::VideoWriter::fourcc('M', 'J', 'P', 'G')
    );

    // 设置分辨率
    cap.set(cv::CAP_PROP_FRAME_WIDTH, 1280);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, 720);

    // 设置帧率
    cap.set(cv::CAP_PROP_FPS, 30);

    std::cout << "Camera opened: "
              << device << std::endl;

    std::cout << "Resolution: "
              << cap.get(cv::CAP_PROP_FRAME_WIDTH)
              << " x "
              << cap.get(cv::CAP_PROP_FRAME_HEIGHT)
              << std::endl;

    // ===================================
    // 3. 初始化原仓库 YOLO
    // ===================================

    std::string config_path = "configs/orbbec.yaml";

    auto config = YAML::LoadFile(config_path);

    bool show_camera =
        config["show_camera"].as<bool>(true);

    bool show_detection =
        config["show_detection"].as<bool>(true);

    try
    {
        // true：开启 YOLO 内部的检测可视化
        auto_aim::YOLO yolo(config_path, show_detection);

        std::cout << "YOLO initialized successfully!"
                  << std::endl;

        cv::Mat frame;

        int frame_count = 0;

        auto last_time =
            std::chrono::steady_clock::now();

        // ===================================
        // 4. 实时图像采集 + YOLO 检测
        // ===================================

        while (true)
        {
            // 读取 Gemini 335 彩色图像
            bool success = cap.read(frame);

            if (!success || frame.empty())
            {
                std::cerr << "Failed to read frame!"
                          << std::endl;
                break;
            }

            frame_count++;

            // 调用原仓库的 YOLO 检测算法
            auto armors = yolo.detect(frame, frame_count);

            // ===================================
            // 5. 计算 FPS
            // ===================================

            auto now =
                std::chrono::steady_clock::now();

            double dt =
                std::chrono::duration<double>(
                    now - last_time
                ).count();

            last_time = now;

            double fps = (dt > 0.0) ? 1.0 / dt : 0.0;

            std::cout
                << "Frame: " << frame_count
                << " | Armors: " << armors.size()
                << " | FPS: " << fps
                << std::endl;

            // ===================================
            // 6. 显示图像
            // ===================================

            // 原始 RGB 相机画面
            if (show_camera)
            {
                cv::imshow("Gemini 335 RGB", frame);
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
        std::cerr << "YOLO error: "
                  << e.what() << std::endl;

        cap.release();
        cv::destroyAllWindows();

        return -1;
    }

    // ===================================
    // 7. 释放资源
    // ===================================

    cap.release();

    cv::destroyAllWindows();

    return 0;
}