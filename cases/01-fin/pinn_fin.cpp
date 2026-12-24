// PINN for the cooling fin in plain C++17, no libraries.
//
//     T'' = m^2 T on 0 < x < 1,  T(0) = 1,  T'(1) = 0,   exact: cosh(m (1 - x)) / cosh(m)
//
// Shows what a framework does behind the scenes: the value and the first two derivatives go
// forward through the network together, and the gradient of the loss comes back through the
// same operations.
//
// Build and run:   g++ -O3 -march=native -std=c++17 pinn_fin.cpp -o pinn_fin && ./pinn_fin
// Options:         ./pinn_fin [m] [width] [points] [steps] [seed]
//                  ./pinn_fin --check      compares the gradient with finite differences

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using Vec = std::vector<double>;
using Jet = std::array<Vec, 3>;             // value, d/dx, d2/dx2 of a whole layer

struct Settings {
    double m = 2.0;             // fin parameter
    int width = 16;             // neurons per hidden layer, two hidden layers
    int points = 40;            // collocation points
    int steps = 20000;          // Adam steps
    unsigned seed = 0;
    double rate = 5e-3;         // Adam step size at the start; it falls to 1 % of this
    double weight = 10.0;       // weight of the two boundary terms
};

class Pinn {
public:
    explicit Pinn(const Settings& s) : cfg(s), size{1, s.width, s.width, 1} {
        std::mt19937 random(s.seed);
        for (int l = 1; l < 4; ++l) {
            std::normal_distribution<double> normal(0.0, std::sqrt(2.0 / (size[l - 1] + size[l])));
            for (int i = 0; i < size[l - 1] * size[l]; ++i) theta.push_back(normal(random));
            theta.insert(theta.end(), size[l], 0.0);
        }
        for (int l = 0; l < 4; ++l)
            for (int d = 0; d < 3; ++d) {
                tape[l][d].assign(size[l], 0.0);
                back[l][d].assign(size[l], 0.0);
            }
    }

    // T, T', T'' at x.
    std::array<double, 3> forward(double x) {
        tape[0][0][0] = 2 * x - 1;
        tape[0][1][0] = 2;
        tape[0][2][0] = 0;
        std::size_t k = 0;
        for (int l = 1; l < 4; ++l) {
            const int in = size[l - 1], out = size[l];
            for (int j = 0; j < out; ++j) {
                double z = theta[k + in * out + j], z1 = 0, z2 = 0;
                for (int i = 0; i < in; ++i) {
                    const double w = theta[k + j * in + i];
                    z += w * tape[l - 1][0][i];
                    z1 += w * tape[l - 1][1][i];
                    z2 += w * tape[l - 1][2][i];
                }
                if (l < 3) {
                    const double h = std::tanh(z), s = 1 - h * h;
                    z2 = s * (z2 - 2 * h * z1 * z1);
                    z1 = s * z1;
                    z = h;
                }
                tape[l][0][j] = z;
                tape[l][1][j] = z1;
                tape[l][2][j] = z2;
            }
            k += (in + 1) * out;
        }
        return {tape[3][0][0], tape[3][1][0], tape[3][2][0]};
    }

    // Adds g dT/dtheta + g1 dT'/dtheta + g2 dT''/dtheta for the last forward call.
    void backward(Vec& grad, double g, double g1, double g2) {
        back[3][0][0] = g;
        back[3][1][0] = g1;
        back[3][2][0] = g2;
        std::size_t k = theta.size();
        for (int l = 3; l >= 1; --l) {
            const int in = size[l - 1], out = size[l];
            k -= (in + 1) * out;
            for (auto& v : back[l - 1]) std::fill(v.begin(), v.end(), 0.0);
            for (int j = 0; j < out; ++j) {
                double b = back[l][0][j], b1 = back[l][1][j], b2 = back[l][2][j];
                if (l < 3) {
                    const double h = tape[l][0][j], s = 1 - h * h;
                    const double z1 = tape[l][1][j] / s, z2 = tape[l][2][j] / s + 2 * h * z1 * z1;
                    b = s * b - 2 * h * s * z1 * b1 - (2 * h * s * z2 + 2 * s * (s - 2 * h * h) * z1 * z1) * b2;
                    b1 = s * b1 - 4 * h * s * z1 * b2;
                    b2 = s * b2;
                }
                grad[k + in * out + j] += b;
                for (int i = 0; i < in; ++i) {
                    const std::size_t w = k + j * in + i;
                    grad[w] += b * tape[l - 1][0][i] + b1 * tape[l - 1][1][i] + b2 * tape[l - 1][2][i];
                    back[l - 1][0][i] += theta[w] * b;
                    back[l - 1][1][i] += theta[w] * b1;
                    back[l - 1][2][i] += theta[w] * b2;
                }
            }
        }
    }

    // Mean squared residual plus weighted boundary terms, and its gradient.
    double loss(Vec& grad) {
        std::fill(grad.begin(), grad.end(), 0.0);
        double total = 0;
        for (int i = 0; i < cfg.points; ++i) {
            const auto t = forward((i + 0.5) / cfg.points);
            const double r = t[2] - cfg.m * cfg.m * t[0], g = 2 * r / cfg.points;
            total += r * r / cfg.points;
            backward(grad, -cfg.m * cfg.m * g, 0, g);
        }
        const double base = forward(0.0)[0] - 1;
        backward(grad, 2 * cfg.weight * base, 0, 0);
        const double tip = forward(1.0)[1];
        backward(grad, 0, 2 * cfg.weight * tip, 0);
        return total + cfg.weight * (base * base + tip * tip);
    }

    double max_error() {
        double worst = 0;
        for (int i = 0; i <= 100; ++i) {
            const double x = i / 100.0;
            worst = std::max(worst, std::fabs(forward(x)[0] - std::cosh(cfg.m * (1 - x)) / std::cosh(cfg.m)));
        }
        return worst;
    }

    Settings cfg;
    Vec theta;

private:
    std::array<int, 4> size;
    std::array<Jet, 4> tape, back;
};

int check_gradient(Pinn& net) {
    Vec grad(net.theta.size()), scratch(net.theta.size());
    net.loss(grad);
    double worst = 0;
    for (std::size_t i = 0; i < grad.size(); ++i) {
        const double keep = net.theta[i], h = 1e-6;
        net.theta[i] = keep + h;
        const double up = net.loss(scratch);
        net.theta[i] = keep - h;
        const double down = net.loss(scratch);
        net.theta[i] = keep;
        worst = std::max(worst, std::fabs((up - down) / (2 * h) - grad[i]) / (1 + std::fabs(grad[i])));
    }
    std::printf("largest relative difference between the two gradients: %.1e\n", worst);
    return worst < 1e-6 ? 0 : 1;
}

int main(int argc, char** argv) {
    Settings cfg;
    if (argc > 1 && std::strcmp(argv[1], "--check") == 0) {
        Pinn net(cfg);
        return check_gradient(net);
    }
    if (argc > 1) cfg.m = std::atof(argv[1]);
    if (argc > 2) cfg.width = std::atoi(argv[2]);
    if (argc > 3) cfg.points = std::atoi(argv[3]);
    if (argc > 4) cfg.steps = std::atoi(argv[4]);
    if (argc > 5) cfg.seed = std::strtoul(argv[5], nullptr, 10);

    Pinn net(cfg);
    const std::size_t n = net.theta.size();
    Vec grad(n), m(n, 0.0), v(n, 0.0);
    std::printf("%zu parameters, %d collocation points, m = %g\n", n, cfg.points, cfg.m);
    const auto start = std::chrono::steady_clock::now();
    for (int k = 0; k <= cfg.steps; ++k) {
        const double f = net.loss(grad);
        if (k % (cfg.steps / 10) == 0) std::printf("step %6d  loss %.3e  max error %.3e\n", k, f, net.max_error());
        const double rate = cfg.rate * std::pow(0.01, double(k) / cfg.steps);
        const double c1 = 1 - std::pow(0.9, k + 1), c2 = 1 - std::pow(0.999, k + 1);
        for (std::size_t i = 0; i < n; ++i) {
            m[i] = 0.9 * m[i] + 0.1 * grad[i];
            v[i] = 0.999 * v[i] + 0.001 * grad[i] * grad[i];
            net.theta[i] -= rate * m[i] / c1 / (std::sqrt(v[i] / c2) + 1e-8);
        }
    }
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::printf("trained in %.2f s\nheat flow into the fin %.6f, exact m tanh(m) = %.6f\n",
                seconds, -net.forward(0.0)[1], cfg.m * std::tanh(cfg.m));
    return 0;
}
