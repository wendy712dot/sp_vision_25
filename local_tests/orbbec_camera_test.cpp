#include <opencv2/opencv.hpp>
#include <iostream>
#include <string>

int main(int argc, char** argv)
{
    std::string device = "/dev/video10";

    if (argc > 1)
        device = argv[1];

    cv::VideoCapture cap(device, cv::CAP_V4L2);

    if (!cap.isOpened())
    {
        std::cerr << "Failed to open " << device << std::endl;
        return -1;
    }

    // 优先尝试 MJPEG 格式
    cap.set(
        cv::CAP_PROP_FOURCC,
        cv::VideoWriter::fourcc('M', 'J', 'P', 'G')
    );

    cap.set(cv::CAP_PROP_FRAME_WIDTH, 1280);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, 720);
    cap.set(cv::CAP_PROP_FPS, 30);

    std::cout << "Camera opened: " << device << std::endl;

    std::cout << "Resolution: "
              << cap.get(cv::CAP_PROP_FRAME_WIDTH)
              << " x "
              << cap.get(cv::CAP_PROP_FRAME_HEIGHT)
              << std::endl;

    cv::Mat frame;

    while (true)
    {
        if (!cap.read(frame) || frame.empty())
        {
            std::cerr << "Failed to read frame!" << std::endl;
            break;
        }

        cv::imshow("Orbbec Gemini 335 RGB", frame);

        if (cv::waitKey(1) == 'q')
            break;
    }

    cap.release();
    cv::destroyAllWindows();

    return 0;
}
