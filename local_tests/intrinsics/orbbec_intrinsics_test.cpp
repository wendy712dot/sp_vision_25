#include <iostream>
#include <iomanip>
#include <memory>
#include <exception>

#include "libobsensor/ObSensor.hpp"

int main()
{
    try
    {
        // 1. 创建 Orbbec SDK 数据管线
        ob::Pipeline pipe;

        // 2. 获取 RGB 相机支持的视频流配置
        auto profiles = pipe.getStreamProfileList(OB_SENSOR_COLOR);

        // 3. 选择与当前 OpenCV 采集一致的模式
        auto colorProfile = profiles->getVideoStreamProfile(
            1280,
            720,
            OB_FORMAT_MJPG,
            30
        );

        if (!colorProfile)
        {
            std::cerr << "Color profile not found!"
                      << std::endl;
            return -1;
        }

        // 4. 读取相机工厂标定参数
        auto intr = colorProfile->getIntrinsic();
        auto dist = colorProfile->getDistortion();

        std::cout << std::fixed
                  << std::setprecision(10);

        std::cout << "\n===== Gemini 335 RGB =====\n";

        std::cout << "Resolution: "
                  << intr.width << " x "
                  << intr.height << "\n";

        // 5. 输出内参
        std::cout << "\n===== Intrinsics =====\n";

        std::cout << "fx = " << intr.fx << "\n";
        std::cout << "fy = " << intr.fy << "\n";
        std::cout << "cx = " << intr.cx << "\n";
        std::cout << "cy = " << intr.cy << "\n";

        // 6. 输出完整畸变参数
        std::cout << "\n===== Distortion =====\n";

        std::cout << "model = "
                  << static_cast<int>(dist.model) << "\n";

        std::cout << "k1 = " << dist.k1 << "\n";
        std::cout << "k2 = " << dist.k2 << "\n";
        std::cout << "k3 = " << dist.k3 << "\n";
        std::cout << "k4 = " << dist.k4 << "\n";
        std::cout << "k5 = " << dist.k5 << "\n";
        std::cout << "k6 = " << dist.k6 << "\n";

        std::cout << "p1 = " << dist.p1 << "\n";
        std::cout << "p2 = " << dist.p2 << "\n";

        // 7. 输出 OpenCV 内参矩阵
        std::cout << "\n===== OpenCV Camera Matrix =====\n";

        std::cout
            << "[" << intr.fx << ", 0, " << intr.cx << "]\n"
            << "[0, " << intr.fy << ", " << intr.cy << "]\n"
            << "[0, 0, 1]\n";

        std::cout << "\nCalibration parameters retrieved!\n";
    }
    catch (const ob::Error& e)
    {
        std::cerr << "Orbbec SDK error: "
                  << e.what() << std::endl;
        return -1;
    }
    catch (const std::exception& e)
    {
        std::cerr << "Error: "
                  << e.what() << std::endl;
        return -1;
    }

    return 0;
}