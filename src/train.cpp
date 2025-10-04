#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "mnist.hpp"

namespace {

struct Options {
    std::string data_dir = "data";
    std::string model = "models/mnist.net";
    std::vector<unsigned> hidden = {128};
    unsigned epochs = 20;
    float learning_rate = 0.05f;
    std::size_t limit = 0;
    unsigned seed = 42;
};

void usage() {
    std::cout <<
        "usage: mnist_train [options]\n"
        "  --data DIR        MNIST directory (IDX or mnist_{train,test}.csv)   [data]\n"
        "  --out FILE        where to save the trained network               [models/mnist.net]\n"
        "  --hidden N[,M..]  hidden layer sizes                              [128]\n"
        "  --epochs N        training epochs                                 [20]\n"
        "  --lr X            learning rate (incremental backprop)            [0.05]\n"
        "  --limit N         use only first N training samples (quick test)\n"
        "  --seed N          random seed for weight init                     [42]\n";
}

std::vector<unsigned> parse_list(const std::string& s) {
    std::vector<unsigned> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) out.push_back(static_cast<unsigned>(std::stoul(item)));
    return out;
}

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char* {
            if (i + 1 >= argc) { usage(); std::exit(2); }
            return argv[++i];
        };
        if (a == "--data") o.data_dir = next();
        else if (a == "--out") o.model = next();
        else if (a == "--hidden") o.hidden = parse_list(next());
        else if (a == "--epochs") o.epochs = std::atoi(next());
        else if (a == "--lr") o.learning_rate = std::atof(next());
        else if (a == "--limit") o.limit = std::strtoul(next(), nullptr, 10);
        else if (a == "--seed") o.seed = std::atoi(next());
        else { usage(); std::exit(a == "-h" || a == "--help" ? 0 : 2); }
    }
    return o;
}

double accuracy(fann* ann, fann_train_data* data) {
    unsigned correct = 0;
    for (unsigned i = 0; i < data->num_data; ++i) {
        const fann_type* out = fann_run(ann, data->input[i]);
        if (mnist::argmax(out) == mnist::argmax(data->output[i])) ++correct;
    }
    return double(correct) / data->num_data;
}

}

int main(int argc, char** argv) {
    const Options opt = parse(argc, argv);

    try {
        std::cout << "loading MNIST from " << opt.data_dir << "...\n";
        fann_train_data* train = mnist::to_fann(mnist::load_dir(opt.data_dir, true, opt.limit));
        fann_train_data* test = mnist::to_fann(mnist::load_dir(opt.data_dir, false));
        std::cout << "train: " << train->num_data << " samples, test: " << test->num_data << " samples\n";

        std::vector<unsigned> layers = {mnist::kPixels};
        layers.insert(layers.end(), opt.hidden.begin(), opt.hidden.end());
        layers.push_back(mnist::kClasses);

        std::srand(opt.seed);
        fann* ann = fann_create_standard_array(static_cast<unsigned>(layers.size()), layers.data());
        fann_set_activation_function_hidden(ann, FANN_SIGMOID_SYMMETRIC);
        fann_set_activation_function_output(ann, FANN_SIGMOID);
        fann_set_training_algorithm(ann, FANN_TRAIN_INCREMENTAL);
        fann_set_learning_rate(ann, opt.learning_rate);
        fann_randomize_weights(ann, -0.1f, 0.1f);

        std::cout << "network:";
        for (unsigned n : layers) std::cout << ' ' << n;
        std::cout << " (" << fann_get_total_connections(ann) << " weights)\n\n";
        std::printf("%5s  %10s  %9s  %9s  %7s\n", "epoch", "train MSE", "train acc", "test acc", "time");

        double test_acc = 0;
        for (unsigned epoch = 1; epoch <= opt.epochs; ++epoch) {
            const auto t0 = std::chrono::steady_clock::now();
            fann_shuffle_train_data(train);
            const float mse = fann_train_epoch(ann, train);
            const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

            const double train_acc = accuracy(ann, train);
            test_acc = accuracy(ann, test);
            std::printf("%5u  %10.5f  %8.2f%%  %8.2f%%  %6.1fs\n", epoch, mse, 100 * train_acc, 100 * test_acc, secs);
            std::fflush(stdout);
        }

        if (fann_save(ann, opt.model.c_str()) != 0) throw std::runtime_error("cannot save model to " + opt.model);
        std::printf("\nfinal test accuracy %.2f%%, model saved to %s\n", 100 * test_acc, opt.model.c_str());

        fann_destroy(ann);
        fann_destroy_train(train);
        fann_destroy_train(test);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
