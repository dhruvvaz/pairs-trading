// Command-line front end: reads "y,x" lines from stdin, writes
// "beta,alpha,innovation,innovation_var" lines to stdout.
//
//   ./kalman_cli <delta> <obs_var> <init_beta> <init_alpha> <init_cov> < in.csv
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "kalman.hpp"

int main(int argc, char** argv) {
    if (argc != 6) {
        std::cerr << "usage: kalman_cli delta obs_var init_beta init_alpha init_cov < y,x csv\n";
        return 2;
    }
    try {
        pairs::KalmanHedge kf(std::atof(argv[1]), std::atof(argv[2]), std::atof(argv[3]),
                              std::atof(argv[4]), std::atof(argv[5]));
        std::string line;
        while (std::getline(std::cin, line)) {
            if (line.empty()) continue;
            const auto comma = line.find(',');
            if (comma == std::string::npos) {
                std::cerr << "bad line: " << line << "\n";
                return 1;
            }
            const double y = std::stod(line.substr(0, comma));
            const double x = std::stod(line.substr(comma + 1));
            const auto s = kf.update(y, x);
            std::printf("%.17g,%.17g,%.17g,%.17g\n", s.beta, s.alpha, s.innovation,
                        s.innovation_var);
        }
    } catch (const std::exception& ex) {
        std::cerr << "error: " << ex.what() << "\n";
        return 1;
    }
    return 0;
}
