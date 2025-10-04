#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <fann.h>

namespace mnist {

constexpr int kSide = 28;
constexpr int kPixels = kSide * kSide;
constexpr int kClasses = 10;

struct Dataset {
    std::vector<std::uint8_t> pixels;
    std::vector<std::uint8_t> labels;

    std::size_t count() const { return labels.size(); }
    const std::uint8_t* image(std::size_t i) const { return pixels.data() + i * kPixels; }
};

Dataset load_idx(const std::string& images_path, const std::string& labels_path);

Dataset load_csv(const std::string& path);

Dataset load_dir(const std::string& dir, bool train, std::size_t limit = 0);

fann_train_data* to_fann(const Dataset& ds);

void to_input(const std::uint8_t* image, fann_type* out);

int argmax(const fann_type* outputs, int n = kClasses);

std::vector<std::uint8_t> normalize_digit(const std::uint8_t* gray, int width, int height);

}
