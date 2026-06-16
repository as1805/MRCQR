// driver_perf.cpp
// Performance benchmark: m = 2^20, n = 10:10:500 (50 values).
// Methods: MRCQR (FP64 / FP32 / FP16) and CholQR2.
// Host<->device copy time excluded from reported times (see mrcqr.hpp).
//
// Host memory: ~8.4 GB (h_A + h_Q at n_max=500).

#include <cstdio>
#include <vector>
#include <random>
#include <cmath>

#include "mrcqr.hpp"
#include "cholqr2.hpp"

int main()
{
    const int m      = 1 << 20;
    const int n_min  = 10, n_max = 500, n_step = 10;
    const int trials = 5;
    const int NN     = (n_max - n_min) / n_step + 1;   // 50 values

    std::vector<double> t_f64(NN), t_f32(NN), t_f16(NN), t_cqr2(NN);

    printf("=== Performance Benchmark: m=2^20, n=%d:%d:%d, trials=%d ===\n\n",
           n_min, n_step, n_max, trials);
    printf("Allocating host buffers ... "); fflush(stdout);

    std::vector<double> h_A((size_t)m * n_max);
    std::vector<double> h_Q((size_t)m * n_max);
    std::vector<double> h_R((size_t)n_max * n_max);

    std::mt19937_64 gen(42ULL);
    std::uniform_real_distribution<double> dis(-1.0, 1.0);
    for (auto& x : h_A) x = dis(gen);
    printf("done\n\n");

    printf("%-5s  %10s  %10s  %10s  %10s\n",
           "n", "FP64(s)", "FP32(s)", "FP16(s)", "CQR2(s)");
    printf("%s\n", std::string(50, '-').c_str());

    int idx = 0;
    for (int n = n_min; n <= n_max; n += n_step, ++idx) {
        const int c = 3 * n;
        double ts;

        mrcqr_fp64(h_A.data(), m, n, c, h_Q.data(), h_R.data(), ts, trials);
        t_f64[idx] = ts;

        mrcqr_fp32(h_A.data(), m, n, c, h_Q.data(), h_R.data(), ts, trials);
        t_f32[idx] = ts;

        mrcqr_fp16(h_A.data(), m, n, c, h_Q.data(), h_R.data(), ts, trials);
        t_f16[idx] = ts;

        cholqr2(h_A.data(), m, n, h_Q.data(), h_R.data(), ts, trials);
        t_cqr2[idx] = ts;

        printf("n=%-3d  %10.6f  %10.6f  %10.6f  %10.6f\n",
               n, t_f64[idx], t_f32[idx], t_f16[idx], t_cqr2[idx]);
        fflush(stdout);
    }

    // MATLAB output
    auto print_arr = [&](const char* name, const std::vector<double>& v) {
        printf("%s = [\n", name);
        for (int i = 0; i < (int)v.size(); i++) {
            printf("  %.8f", v[i]);
            if ((i + 1) % 10 == 0 || i == (int)v.size() - 1) printf("\n");
        }
        printf("];\n\n");
    };

    printf("\n%% === MATLAB DATA (m=2^20, n=%d:%d:%d, trials=%d) ===\n\n",
           n_min, n_step, n_max, trials);
    printf("cols = %d:%d:%d;\n\n", n_min, n_step, n_max);
    print_arr("fp64_times",    t_f64);
    print_arr("fp32_times",    t_f32);
    print_arr("fp16_times",    t_f16);
    print_arr("cholqr2_times", t_cqr2);

    return 0;
}
