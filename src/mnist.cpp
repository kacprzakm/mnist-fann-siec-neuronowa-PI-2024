#include "mnist.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <sys/stat.h>

namespace mnist {

namespace {

std::uint32_t read_be32(std::istream& in) {
    unsigned char b[4];
    if (!in.read(reinterpret_cast<char*>(b), 4)) throw std::runtime_error("unexpected end of IDX file");
    return (std::uint32_t(b[0]) << 24) | (std::uint32_t(b[1]) << 16) | (std::uint32_t(b[2]) << 8) | b[3];
}

bool file_exists(const std::string& path) {
    struct stat st;
    return stat(path.c_str(), &st) == 0;
}

}

Dataset load_idx(const std::string& images_path, const std::string& labels_path) {
    std::ifstream img(images_path, std::ios::binary);
    std::ifstream lbl(labels_path, std::ios::binary);
    if (!img) throw std::runtime_error("cannot open " + images_path);
    if (!lbl) throw std::runtime_error("cannot open " + labels_path);

    if (read_be32(img) != 0x00000803) throw std::runtime_error(images_path + ": not an IDX image file");
    if (read_be32(lbl) != 0x00000801) throw std::runtime_error(labels_path + ": not an IDX label file");

    const std::uint32_t n = read_be32(img);
    const std::uint32_t rows = read_be32(img);
    const std::uint32_t cols = read_be32(img);
    if (rows != kSide || cols != kSide) throw std::runtime_error("expected 28x28 images");
    if (read_be32(lbl) != n) throw std::runtime_error("image and label counts differ");

    Dataset ds;
    ds.pixels.resize(std::size_t(n) * kPixels);
    ds.labels.resize(n);
    img.read(reinterpret_cast<char*>(ds.pixels.data()), ds.pixels.size());
    lbl.read(reinterpret_cast<char*>(ds.labels.data()), ds.labels.size());
    if (!img || !lbl) throw std::runtime_error("truncated IDX file");
    return ds;
}

Dataset load_csv(const std::string& path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("cannot open " + path);

    Dataset ds;
    std::string line;
    while (std::getline(file, line)) {
        if (line.empty()) continue;
        if (!std::isdigit(static_cast<unsigned char>(line[0]))) continue;

        std::stringstream ss(line);
        std::string value;
        std::getline(ss, value, ',');
        ds.labels.push_back(static_cast<std::uint8_t>(std::stoi(value)));

        int read = 0;
        while (std::getline(ss, value, ',')) {
            ds.pixels.push_back(static_cast<std::uint8_t>(std::stoi(value)));
            ++read;
        }
        if (read != kPixels) throw std::runtime_error(path + ": expected 784 pixels per row");
    }
    return ds;
}

Dataset load_dir(const std::string& dir, bool train, std::size_t limit) {
    const std::string prefix = dir + (train ? "/train" : "/t10k");
    Dataset ds;
    if (file_exists(prefix + "-images-idx3-ubyte")) {
        ds = load_idx(prefix + "-images-idx3-ubyte", prefix + "-labels-idx1-ubyte");
    } else {
        ds = load_csv(dir + (train ? "/mnist_train.csv" : "/mnist_test.csv"));
    }
    if (limit && limit < ds.count()) {
        ds.labels.resize(limit);
        ds.pixels.resize(limit * kPixels);
    }
    return ds;
}

void to_input(const std::uint8_t* image, fann_type* out) {
    for (int i = 0; i < kPixels; ++i) out[i] = static_cast<fann_type>(image[i] / 255.0);
}

fann_train_data* to_fann(const Dataset& ds) {
    fann_train_data* data = fann_create_train(static_cast<unsigned>(ds.count()), kPixels, kClasses);
    for (std::size_t i = 0; i < ds.count(); ++i) {
        to_input(ds.image(i), data->input[i]);
        for (int c = 0; c < kClasses; ++c) data->output[i][c] = (c == ds.labels[i]) ? 1 : 0;
    }
    return data;
}

int argmax(const fann_type* outputs, int n) {
    return static_cast<int>(std::max_element(outputs, outputs + n) - outputs);
}

namespace {

float sample(const std::vector<float>& img, int w, int h, float x, float y) {
    const int x0 = static_cast<int>(std::floor(x)), y0 = static_cast<int>(std::floor(y));
    const float fx = x - x0, fy = y - y0;
    auto at = [&](int xx, int yy) {
        return (xx < 0 || yy < 0 || xx >= w || yy >= h) ? 0.f : img[yy * w + xx];
    };
    return (at(x0, y0) * (1 - fx) + at(x0 + 1, y0) * fx) * (1 - fy) +
           (at(x0, y0 + 1) * (1 - fx) + at(x0 + 1, y0 + 1) * fx) * fy;
}

}

std::vector<std::uint8_t> normalize_digit(const std::uint8_t* gray, int width, int height) {
    const int n = width * height;

    double mean = 0;
    for (int i = 0; i < n; ++i) mean += gray[i];
    mean /= n;
    const bool invert = mean > 127;

    std::vector<float> ink(n);
    for (int i = 0; i < n; ++i) {
        float v = invert ? 255.f - gray[i] : gray[i];
        ink[i] = v < 64 ? 0.f : v;
    }

    int x0 = width, y0 = height, x1 = -1, y1 = -1;
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x)
            if (ink[y * width + x] > 0) {
                x0 = std::min(x0, x); x1 = std::max(x1, x);
                y0 = std::min(y0, y); y1 = std::max(y1, y);
            }
    std::vector<std::uint8_t> out(kPixels, 0);
    if (x1 < 0) return out;

    const int bw = x1 - x0 + 1, bh = y1 - y0 + 1;
    const float scale = 20.f / std::max(bw, bh);
    const int sw = std::max(1, static_cast<int>(std::lround(bw * scale)));
    const int sh = std::max(1, static_cast<int>(std::lround(bh * scale)));
    std::vector<float> small(sw * sh, 0.f);
    const int ss = std::max(1, static_cast<int>(std::ceil(1.f / scale)));
    for (int y = 0; y < sh; ++y)
        for (int x = 0; x < sw; ++x) {
            float acc = 0;
            for (int sy = 0; sy < ss; ++sy)
                for (int sx = 0; sx < ss; ++sx)
                    acc += sample(ink, width, height,
                                  x0 + (x + (sx + 0.5f) / ss) / scale - 0.5f,
                                  y0 + (y + (sy + 0.5f) / ss) / scale - 0.5f);
            small[y * sw + x] = acc / (ss * ss);
        }

    double mass = 0, cx = 0, cy = 0;
    for (int y = 0; y < sh; ++y)
        for (int x = 0; x < sw; ++x) {
            const float v = small[y * sw + x];
            mass += v; cx += v * x; cy += v * y;
        }
    if (mass <= 0) return out;
    cx /= mass; cy /= mass;
    const int ox = static_cast<int>(std::lround(kSide / 2.0 - cx - 0.5));
    const int oy = static_cast<int>(std::lround(kSide / 2.0 - cy - 0.5));

    float peak = 0;
    for (float v : small) peak = std::max(peak, v);
    for (int y = 0; y < sh; ++y)
        for (int x = 0; x < sw; ++x) {
            const int tx = x + ox, ty = y + oy;
            if (tx < 0 || ty < 0 || tx >= kSide || ty >= kSide) continue;
            out[ty * kSide + tx] = static_cast<std::uint8_t>(std::lround(255.f * small[y * sw + x] / peak));
        }
    return out;
}

}
