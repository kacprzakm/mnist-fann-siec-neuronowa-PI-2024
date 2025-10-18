#include <iostream>
#include <string>
#include <vector>

#include <opencv2/opencv.hpp>

#include "mnist.hpp"

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cout << "usage: mnist_camera MODEL [CAMERA_INDEX]\n";
        return 2;
    }

    fann* ann = fann_create_from_file(argv[1]);
    if (!ann) { std::cerr << "error: cannot load network from " << argv[1] << "\n"; return 1; }

    cv::VideoCapture cap(argc > 2 ? std::atoi(argv[2]) : 0);
    if (!cap.isOpened()) { std::cerr << "error: cannot open camera\n"; return 1; }

    std::vector<fann_type> input(mnist::kPixels);
    cv::Mat frame, gray, binary;
    while (true) {
        cap >> frame;
        if (frame.empty()) break;

        cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
        cv::GaussianBlur(gray, gray, cv::Size(5, 5), 0);
        cv::adaptiveThreshold(gray, binary, 255, cv::ADAPTIVE_THRESH_GAUSSIAN_C, cv::THRESH_BINARY_INV, 31, 15);

        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(binary, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

        for (const auto& contour : contours) {
            const cv::Rect box = cv::boundingRect(contour);
            if (box.height < 30 || box.height > frame.rows * 0.9 || box.width > box.height * 1.5) continue;

            const int pad = box.height / 5;
            const cv::Rect roi_box = (box + cv::Size(2 * pad, 2 * pad) - cv::Point(pad, pad)) &
                                     cv::Rect(0, 0, binary.cols, binary.rows);
            const cv::Mat roi = binary(roi_box).clone();

            const std::vector<std::uint8_t> digit = mnist::normalize_digit(roi.data, roi.cols, roi.rows);
            mnist::to_input(digit.data(), input.data());
            const fann_type* out = fann_run(ann, input.data());
            const int pred = mnist::argmax(out);

            cv::rectangle(frame, box, cv::Scalar(0, 200, 0), 2);
            cv::putText(frame, std::to_string(pred) + " (" + std::to_string(int(out[pred] * 100)) + "%)",
                        box.tl() + cv::Point(0, -8), cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0, 200, 0), 2);
        }

        cv::imshow("mnist-fann: camera (q = quit)", frame);
        cv::imshow("mnist-fann: binary", binary);
        if (cv::waitKey(1) == 'q') break;
    }

    fann_destroy(ann);
    return 0;
}
