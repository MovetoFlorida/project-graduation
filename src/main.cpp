#include "io.h"
#include "dmdc.h"
#include <iostream>
#include <iomanip>
#include <chrono>
#include <string>
#include <cstdlib>
#include <tuple>

struct Args {
    std::string data_path;
    std::string out_path;
    int rank_r;
    int rank_p;
    bool sweep;
    int sweep_max;

    Args() : data_path("../data/data.csv"),
             out_path("../data/dmdc_result.csv"),
             rank_r(-1), rank_p(-1),
             sweep(false), sweep_max(48) {}
};

static Args parseArgs(int argc, char* argv[]) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if      (arg == "--data"      && i+1 < argc) a.data_path = argv[++i];
        else if (arg == "--output"    && i+1 < argc) a.out_path  = argv[++i];
        else if (arg == "--rank_r"    && i+1 < argc) a.rank_r    = std::atoi(argv[++i]);
        else if (arg == "--rank_p"    && i+1 < argc) a.rank_p    = std::atoi(argv[++i]);
        else if (arg == "--sweep")     a.sweep = true;
        else if (arg == "--sweep_max" && i+1 < argc) a.sweep_max = std::atoi(argv[++i]);
        else if (arg == "--help" || arg == "-h") {
            std::cout
              << "Usage: dmdc_rom [options]\n"
              << "  --data      <path>   Input data CSV      (default: ../data/data.csv)\n"
              << "  --output    <path>   Output result CSV    (default: ../data/dmdc_result.csv)\n"
              << "  --rank_r    <int>    Output SVD rank      (-1 = auto)\n"
              << "  --rank_p    <int>    Input SVD rank       (-1 = auto)\n"
              << "  --sweep              Sweep rank_r\n"
              << "  --sweep_max <int>    Max rank for sweep   (default: 48)\n";
            std::exit(0);
        }
    }
    return a;
}

typedef std::chrono::high_resolution_clock Clock;
typedef std::chrono::duration<double, std::milli> Ms;

struct RunResult {
    DMDcResult res;
    Eigen::MatrixXd Xpred;
    double mean_err;
    double max_err;
    double t_decomp;
    double t_pred;
};

int main(int argc, char* argv[]) {
    Args args = parseArgs(argc, argv);

    std::cout << "========================================\n"
              << "  DMDc Reduced-Order Model\n"
              << "========================================\n\n";

    Clock::time_point t0 = Clock::now();
    io::SnapshotData snap = io::readData(args.data_path);
    Clock::time_point t_io = Clock::now();
    std::cout << "  I/O time: " << Ms(t_io - t0).count() << " ms\n\n";

    int n_nodes = snap.n_nodes;
    int n_times = snap.n_times;
    int m = n_times - 1;

    // State = [Ux; Uy], Control = T
    Eigen::MatrixXd state(2 * n_nodes, n_times);
    state.topRows(n_nodes)    = snap.Ux;
    state.bottomRows(n_nodes) = snap.Uy;

    Eigen::MatrixXd X  = state.leftCols(m);
    Eigen::MatrixXd Xp = state.rightCols(m);
    Eigen::MatrixXd U  = snap.T.leftCols(m);

    int n = static_cast<int>(X.rows());
    int l = static_cast<int>(U.rows());

    std::cout << "  State dim  n = " << n << "  (Ux: " << n_nodes << " + Uy: " << n_nodes << ")\n"
              << "  Control dim l = " << l << "  (temperature)\n"
              << "  Snapshot pairs m = " << m << "\n\n";

    DMDc dmdc(X, Xp, U);

    // SVD analysis
    SVDAnalysis sva = dmdc.analyzeSVD();

    std::cout << "==== SVD Analysis (X' output space) ====\n";
    std::cout << std::setw(6)  << "mode"
              << std::setw(18) << "sigma"
              << std::setw(16) << "energy(%)"
              << std::setw(16) << "cumul(%)" << '\n';
    std::cout << std::string(56, '-') << '\n';

    for (int i = 0; i < sva.singular_values.size(); ++i) {
        std::cout << std::setw(6)  << (i + 1)
                  << std::setw(18) << std::scientific << std::setprecision(6)
                  << sva.singular_values(i)
                  << std::setw(16) << std::fixed << std::setprecision(4)
                  << sva.energy_per_mode(i) * 100.0
                  << std::setw(16) << sva.energy_ratio(i) * 100.0 << '\n';
    }

    std::cout << "\n  Recommended rank:\n"
              << "    elbow method    : r = " << sva.recommended_r << '\n'
              << "    99%  energy     : r = " << sva.r_99 << '\n'
              << "    99.9% energy    : r = " << sva.r_999 << '\n'
              << "    99.99% energy   : r = " << sva.r_9999 << "\n\n";

    if (args.rank_r <= 0) {
        args.rank_r = sva.recommended_r;
        std::cout << "  >> Auto rank_r = " << args.rank_r << " (elbow)\n\n";
    }

    // Helper lambda replaced with explicit function via struct
    // Run once at given rank
    auto runOnce = [&](int r_val) -> RunResult {
        RunResult rr;
        Clock::time_point t1 = Clock::now();
        rr.res = dmdc.compute(r_val, args.rank_p);
        Clock::time_point t2 = Clock::now();

        Eigen::VectorXd x0 = X.col(0);
        Clock::time_point t3 = Clock::now();
        rr.Xpred = dmdc.predict(rr.res, x0, U);
        Clock::time_point t4 = Clock::now();

        Eigen::VectorXd errors(m);
        for (int k = 0; k < m; ++k) {
            double denom = Xp.col(k).norm();
            errors(k) = (denom > 0) ? (rr.Xpred.col(k) - Xp.col(k)).norm() / denom
                                    : (rr.Xpred.col(k) - Xp.col(k)).norm();
        }

        rr.mean_err = errors.mean();
        rr.max_err  = errors.maxCoeff();
        rr.t_decomp = Ms(t2 - t1).count();
        rr.t_pred   = Ms(t4 - t3).count();
        return rr;
    };

    // Rank sweep mode
    if (args.sweep) {
        int rmax = (std::min)(args.sweep_max, m);
        std::cout << "==== Rank Sweep (rank_r = 1 .. " << rmax << ") ====\n";
        std::cout << std::setw(8)  << "rank_r"
                  << std::setw(14) << "energy(%)"
                  << std::setw(18) << "mean_L2_err"
                  << std::setw(18) << "max_L2_err"
                  << std::setw(12) << "decomp(ms)"
                  << std::setw(12) << "pred(ms)"
                  << "  note" << '\n';
        std::cout << std::string(90, '-') << '\n';

        for (int r = 1; r <= rmax; ++r) {
            RunResult rr = runOnce(r);
            double energy_pct = sva.energy_ratio(r - 1) * 100.0;

            std::cout << std::setw(8)  << r
                      << std::setw(14) << std::fixed << std::setprecision(4) << energy_pct
                      << std::setw(18) << std::scientific << std::setprecision(6) << rr.mean_err
                      << std::setw(18) << rr.max_err
                      << std::setw(12) << std::fixed << std::setprecision(2) << rr.t_decomp
                      << std::setw(12) << rr.t_pred;

            if (r == sva.recommended_r) std::cout << "  <-- elbow";
            if (r == sva.r_99)          std::cout << "  [99%]";
            if (r == sva.r_999)         std::cout << "  [99.9%]";

            std::cout << '\n';
        }
        std::cout << '\n';
        return 0;
    }

    // Single rank run
    RunResult rr = runOnce(args.rank_r);

    std::cout << "\n---- Results (rank_r = " << rr.res.rank_r
              << ", rank_p = " << rr.res.rank_p << ") ----\n"
              << "  Mean relative L2 error : " << std::scientific << std::setprecision(6) << rr.mean_err << '\n'
              << "  Max  relative L2 error : " << rr.max_err << '\n'
              << "  Decomposition time     : " << std::fixed << std::setprecision(2) << rr.t_decomp << " ms\n"
              << "  Prediction time        : " << rr.t_pred << " ms\n"
              << "  Total ROM time         : " << (rr.t_decomp + rr.t_pred) << " ms\n\n";

    // Per-timestep error
    std::cout << "---- Per-timestep error ----\n";
    for (int k = 0; k < m; ++k) {
        double denom = Xp.col(k).norm();
        double err = (denom > 0) ? (rr.Xpred.col(k) - Xp.col(k)).norm() / denom
                                 : (rr.Xpred.col(k) - Xp.col(k)).norm();
        std::cout << "  t = " << std::setw(8) << std::fixed << std::setprecision(1)
                  << snap.times[k + 1]
                  << "  L2 err = " << std::scientific << std::setprecision(6) << err << '\n';
    }

    // Eigenvalues
    std::cout << "\n---- Eigenvalues (discrete-time) ----\n";
    for (int i = 0; i < rr.res.eigenvalues.size(); ++i) {
        std::complex<double> ev = rr.res.eigenvalues(i);
        std::cout << "  lambda_" << i << " = "
                  << std::fixed << std::setprecision(6) << ev.real()
                  << " + " << ev.imag() << "i"
                  << "   |lambda| = " << std::abs(ev) << '\n';
    }

    // Write results
    Eigen::MatrixXd Ux_pred = rr.Xpred.topRows(n_nodes);
    Eigen::MatrixXd Uy_pred = rr.Xpred.bottomRows(n_nodes);
    Eigen::MatrixXd T_pred = snap.T.rightCols(m);

    io::writeResultCSV(args.out_path, snap, T_pred, Ux_pred, Uy_pred);

    std::cout << "\nDone. Results written to: " << args.out_path << '\n';
    return 0;
}
