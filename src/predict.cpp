#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "mnist.hpp"

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

namespace {

void usage() {
    std::cout <<
        "usage: mnist_predict MODEL IMAGE [IMAGE...]\n"
        "       mnist_predict MODEL --test INDEX [--data DIR]\n"
        "\n"
        "IMAGE is any picture of a single digit (dark on light or light on dark);\n"
        "it is cropped, scaled and centered the same way MNIST digits are.\n";
}

void print_digit(const std::uint8_t* img) {
    static const char* shades = " .:-=+*#%@";
    for (int y = 0; y < mnist::kSide; ++y) {
        std::string row;
        for (int x = 0; x < mnist::kSide; ++x) {
            const char c = shades[img[y * mnist::kSide + x] * 9 / 255];
            row += c;
            row += c;
        }
        std::cout << "  |" << row << "|\n";
    }
}

void classify(fann* ann, const std::uint8_t* img, const std::string& name, int label = -1) {
    std::vector<fann_type> input(mnist::kPixels);
    mnist::to_input(img, input.data());
    const fann_type* out = fann_run(ann, input.data());
    const int best = mnist::argmax(out);

    std::cout << "\n" << name << "\n";
    print_digit(img);
    for (int c = 0; c < mnist::kClasses; ++c) {
        const int bar = static_cast<int>(out[c] * 40 + 0.5);
        std::printf("  %d  %.3f  %s%s\n", c, out[c], std::string(bar, '#').c_str(), c == best ? "  <" : "");
    }
    std::printf("  prediction: %d", best);
    if (label >= 0) std::printf("   label: %d   %s", label, label == best ? "OK" : "WRONG");
    std::printf("\n");
}

}

int main(int argc, char** argv) {
    if (argc < 3) { usage(); return 2; }

    fann* ann = fann_create_from_file(argv[1]);
    if (!ann) { std::cerr << "error: cannot load network from " << argv[1] << "\n"; return 1; }

    try {
        std::vector<std::string> images;
        std::string data_dir = "data";
        long test_index = -1;
        for (int i = 2; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--test" && i + 1 < argc) test_index = std::atol(argv[++i]);
            else if (a == "--data" && i + 1 < argc) data_dir = argv[++i];
            else images.push_back(a);
        }

        if (test_index >= 0) {
            const mnist::Dataset test = mnist::load_dir(data_dir, false);
            if (static_cast<std::size_t>(test_index) >= test.count())
                throw std::runtime_error("test index out of range (0.." + std::to_string(test.count() - 1) + ")");
            classify(ann, test.image(test_index), "test sample #" + std::to_string(test_index), test.labels[test_index]);
        }

        for (const std::string& path : images) {
            int w, h, channels;
            std::uint8_t* gray = stbi_load(path.c_str(), &w, &h, &channels, 1);
            if (!gray) throw std::runtime_error("cannot read image " + path + ": " + stbi_failure_reason());
            const std::vector<std::uint8_t> digit = mnist::normalize_digit(gray, w, h);
            stbi_image_free(gray);
            classify(ann, digit.data(), path);
        }
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        fann_destroy(ann);
        return 1;
    }

    fann_destroy(ann);
    return 0;
}
