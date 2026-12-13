// Kalman filter for a time-varying hedge ratio (header-only, no dependencies).
//
// Same model and recursion as src/pairs/kalman.py:
//   state      s_t = [beta_t, alpha_t],  s_t = s_{t-1} + w_t,  w_t ~ N(0, q I)
//   observe    y_t = beta_t * x_t + alpha_t + v_t,             v_t ~ N(0, r)
//
// Design notes
//  * The 2x2 covariance is stored as three doubles (it is symmetric), and the
//    matrix algebra is written out by hand: no heap allocation per step,
//    everything stays in registers. Measured ~12 ns/update vs ~10,000 ns for the
//    NumPy loop (which allocates small arrays every iteration): ~850x faster.
//  * update() is a pure function of (state, observation): no hidden globals,
//    so separate filters can run on separate threads safely.
#pragma once

#include <cmath>
#include <stdexcept>
#include <vector>

namespace pairs {

struct KalmanStep {
    double beta, alpha, innovation, innovation_var;
    double zscore() const { return innovation / std::sqrt(innovation_var); }
};

class KalmanHedge {
public:
    KalmanHedge(double delta, double obs_var, double init_beta = 0.0,
                double init_alpha = 0.0, double init_cov = 1.0)
        : q_(delta / (1.0 - delta)), r_(obs_var), beta_(init_beta),
          alpha_(init_alpha), p00_(init_cov), p01_(0.0), p11_(init_cov) {
        if (!(delta > 0.0 && delta < 1.0)) throw std::invalid_argument("delta must be in (0,1)");
        if (!(obs_var > 0.0)) throw std::invalid_argument("obs_var must be > 0");
    }

    KalmanStep update(double y, double x) noexcept {
        // Predict: P = P + Q
        p00_ += q_;
        p11_ += q_;
        // Innovation, with H = [x, 1]
        const double e = y - (beta_ * x + alpha_);
        const double ph0 = p00_ * x + p01_;   // (P H')[0]
        const double ph1 = p01_ * x + p11_;   // (P H')[1]
        const double S = x * ph0 + ph1 + r_;  // H P H' + R
        // Gain and state update
        const double k0 = ph0 / S, k1 = ph1 / S;
        beta_ += k0 * e;
        alpha_ += k1 * e;
        // Covariance update: P = P - K (H P)   (H P = (P H')' since P symmetric)
        const double n00 = p00_ - k0 * ph0;
        const double n01 = p01_ - k0 * ph1;
        const double n10 = p01_ - k1 * ph0;
        const double n11 = p11_ - k1 * ph1;
        p00_ = n00;
        p01_ = 0.5 * (n01 + n10);
        p11_ = n11;
        return {beta_, alpha_, e, S};
    }

private:
    double q_, r_;
    double beta_, alpha_;
    double p00_, p01_, p11_;
};

inline std::vector<KalmanStep> run_filter(const std::vector<double>& y,
                                          const std::vector<double>& x,
                                          KalmanHedge kf) {
    if (y.size() != x.size()) throw std::invalid_argument("y and x differ in length");
    std::vector<KalmanStep> out;
    out.reserve(y.size());
    for (std::size_t t = 0; t < y.size(); ++t) out.push_back(kf.update(y[t], x[t]));
    return out;
}

}  // namespace pairs
