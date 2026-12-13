// Unit tests and a micro-benchmark for kalman.hpp (no framework needed).
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

#include "kalman.hpp"

static int failures = 0;
#define CHECK(cond)                                                             \
    do {                                                                        \
        if (!(cond)) {                                                          \
            std::fprintf(stderr, "FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond); \
            ++failures;                                                         \
        }                                                                       \
    } while (0)

static void random_walk_pair(std::size_t n, double beta, double alpha, unsigned seed,
                             std::vector<double>& y, std::vector<double>& x) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> step(0.0, 0.02), noise(0.0, 0.01);
    y.resize(n);
    x.resize(n);
    double lx = 4.0;
    for (std::size_t t = 0; t < n; ++t) {
        lx += step(rng);
        x[t] = lx;
        y[t] = beta * lx + alpha + noise(rng);
    }
}

static void test_converges() {
    std::vector<double> y, x;
    random_walk_pair(2000, 1.5, 0.2, 1, y, x);
    auto out = pairs::run_filter(y, x, pairs::KalmanHedge(1e-7, 1e-4));
    CHECK(std::fabs(out.back().beta - 1.5) < 0.05);
}

static void test_no_look_ahead() {
    std::vector<double> y, x;
    random_walk_pair(300, 1.2, 0.0, 2, y, x);
    auto a = pairs::run_filter(y, x, pairs::KalmanHedge(1e-4, 1e-3));
    for (std::size_t t = 200; t < y.size(); ++t) { y[t] += 5.0; x[t] -= 3.0; }
    auto b = pairs::run_filter(y, x, pairs::KalmanHedge(1e-4, 1e-3));
    for (std::size_t t = 0; t < 200; ++t) CHECK(a[t].beta == b[t].beta && a[t].zscore() == b[t].zscore());
}

static void test_covariance_stays_valid() {
    // Innovation variance must always be >= observation noise (P stays PSD).
    std::vector<double> y, x;
    random_walk_pair(100000, 0.8, 0.1, 3, y, x);
    auto out = pairs::run_filter(y, x, pairs::KalmanHedge(1e-6, 1e-3, 0.0, 0.0, 1.0));
    for (const auto& s : out) CHECK(s.innovation_var >= 1e-3 && std::isfinite(s.beta));
}

static void test_rejects_bad_parameters() {
    bool threw = false;
    try { pairs::KalmanHedge bad(1.5, 1e-3); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
    threw = false;
    try { pairs::KalmanHedge bad(1e-4, 0.0); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
}

static void benchmark() {
    const std::size_t n = 10'000'000;
    std::vector<double> y, x;
    random_walk_pair(n, 1.1, 0.0, 4, y, x);
    pairs::KalmanHedge kf(1e-7, 1e-3);
    double sink = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (std::size_t t = 0; t < n; ++t) sink += kf.update(y[t], x[t]).innovation;
    const auto t1 = std::chrono::steady_clock::now();
    const double ns = std::chrono::duration<double, std::nano>(t1 - t0).count() / n;
    std::printf("benchmark: %.2f ns per update (%.0f million updates/s)  [checksum %.3f]\n",
                ns, 1e3 / ns, sink);
}

int main() {
    test_converges();
    test_no_look_ahead();
    test_covariance_stays_valid();
    test_rejects_bad_parameters();
    if (failures) {
        std::fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("all C++ tests passed\n");
    benchmark();
    return 0;
}
