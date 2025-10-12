#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "mnist.hpp"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

namespace {

const std::uint8_t kFont[10][5] = {
    {7, 5, 5, 5, 7}, {2, 6, 2, 2, 7}, {7, 1, 7, 4, 7}, {7, 1, 7, 1, 7}, {5, 5, 7, 1, 1},
    {7, 4, 7, 1, 7}, {7, 4, 7, 5, 7}, {7, 1, 2, 2, 2}, {7, 5, 7, 5, 7}, {7, 5, 7, 1, 7},
};

struct Rgb { std::uint8_t r, g, b; };

const Rgb kBackground{24, 24, 27};
const Rgb kCorrect{46, 160, 67};
const Rgb kWrong{218, 54, 51};
const Rgb kText{255, 255, 255};

struct Canvas {
    int w, h;
    std::vector<std::uint8_t> px;
    Canvas(int w_, int h_) : w(w_), h(h_), px(std::size_t(w_) * h_ * 3) {}

    void set(int x, int y, Rgb c) {
        if (x < 0 || y < 0 || x >= w || y >= h) return;
        std::uint8_t* p = &px[(std::size_t(y) * w + x) * 3];
        p[0] = c.r; p[1] = c.g; p[2] = c.b;
    }
    void fill(int x, int y, int fw, int fh, Rgb c) {
        for (int yy = y; yy < y + fh; ++yy)
            for (int xx = x; xx < x + fw; ++xx) set(xx, yy, c);
    }
    void digit(int x, int y, int d, int s, Rgb c) {
        for (int row = 0; row < 5; ++row)
            for (int col = 0; col < 3; ++col)
                if (kFont[d][row] & (4 >> col)) fill(x + col * s, y + row * s, s, s, c);
    }
};

void usage() {
    std::cout <<
        "usage: mnist_grid MODEL [options]\n"
        "  --data DIR    MNIST directory             [data]\n"
        "  --out FILE    output PNG                  [docs/predictions.png]\n"
        "  --size N      grid is N x N digits        [10]\n"
        "  --scale S     pixel size of one MNIST px  [3]\n"
        "  --offset K    first test sample to show   [0]\n";
}

}

int main(int argc, char** argv) {
    if (argc < 2 || argv[1][0] == '-') { usage(); return 2; }

    std::string data_dir = "data", out_path = "docs/predictions.png";
    int n = 10, scale = 3;
    std::size_t offset = 0;
    for (int i = 2; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        if (a == "--data") data_dir = argv[i + 1];
        else if (a == "--out") out_path = argv[i + 1];
        else if (a == "--size") n = std::atoi(argv[i + 1]);
        else if (a == "--scale") scale = std::atoi(argv[i + 1]);
        else if (a == "--offset") offset = std::strtoul(argv[i + 1], nullptr, 10);
        else { usage(); return 2; }
    }

    fann* ann = fann_create_from_file(argv[1]);
    if (!ann) { std::cerr << "error: cannot load network from " << argv[1] << "\n"; return 1; }

    mnist::Dataset test;
    try {
        test = mnist::load_dir(data_dir, false);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    if (offset + std::size_t(n) * n > test.count()) { std::cerr << "error: not enough test samples\n"; return 1; }

    const int border = scale;
    const int gap = scale;
    const int digit_px = mnist::kSide * scale;
    const int tile = digit_px + 2 * border;
    const int font = std::max(2, scale - 1);
    Canvas img(n * tile + (n + 1) * gap, n * tile + (n + 1) * gap);
    img.fill(0, 0, img.w, img.h, kBackground);

    std::vector<fann_type> input(mnist::kPixels);
    int correct = 0;
    for (int k = 0; k < n * n; ++k) {
        const std::size_t idx = offset + k;
        const std::uint8_t* digit = test.image(idx);
        mnist::to_input(digit, input.data());
        const int pred = mnist::argmax(fann_run(ann, input.data()));
        const int label = test.labels[idx];
        const bool ok = pred == label;
        correct += ok;

        const int x0 = gap + (k % n) * (tile + gap);
        const int y0 = gap + (k / n) * (tile + gap);
        const Rgb frame = ok ? kCorrect : kWrong;
        img.fill(x0, y0, tile, tile, frame);
        for (int y = 0; y < mnist::kSide; ++y)
            for (int x = 0; x < mnist::kSide; ++x) {
                const std::uint8_t v = digit[y * mnist::kSide + x];
                img.fill(x0 + border + x * scale, y0 + border + y * scale, scale, scale, Rgb{v, v, v});
            }

        const int bw = 3 * font + 2 * font, bh = 5 * font + 2 * font;
        img.fill(x0 + border, y0 + border, bw, bh, frame);
        img.digit(x0 + border + font, y0 + border + font, pred, font, kText);
        if (!ok) {
            const int bx = x0 + tile - border - bw, by = y0 + tile - border - bh;
            img.fill(bx, by, bw, bh, kCorrect);
            img.digit(bx + font, by + font, label, font, kText);
        }
    }
    fann_destroy(ann);

    if (!stbi_write_png(out_path.c_str(), img.w, img.h, 3, img.px.data(), img.w * 3)) {
        std::cerr << "error: cannot write " << out_path << "\n";
        return 1;
    }
    std::printf("%d/%d correct (%.1f%%) on test samples %zu..%zu -> %s\n", correct, n * n,
                100.0 * correct / (n * n), offset, offset + n * n - 1, out_path.c_str());
    return 0;
}
