#include "dmdc.h"
#include <Eigen/SVD>
#include <Eigen/Eigenvalues>
#include <iostream>
#include <algorithm>
#include <cmath>

DMDc::DMDc(const Eigen::MatrixXd& X,
           const Eigen::MatrixXd& Xp,
           const Eigen::MatrixXd& U)
    : X_(X), Xp_(Xp), U_(U),
      n_(static_cast<int>(X.rows())),
      l_(static_cast<int>(U.rows())),
      m_(static_cast<int>(X.cols()))
{
    if (Xp.rows() != n_ || Xp.cols() != m_)
        throw std::runtime_error("X and X' dimension mismatch");
    if (U.cols() != m_)
        throw std::runtime_error("Control matrix column count != snapshot count");
}

static void truncatedSVD(const Eigen::MatrixXd& M, int rank,
                         Eigen::MatrixXd& U_out,
                         Eigen::VectorXd& S_out,
                         Eigen::MatrixXd& V_out) {
    Eigen::BDCSVD<Eigen::MatrixXd> svd(M, Eigen::ComputeThinU | Eigen::ComputeThinV);
    const Eigen::VectorXd& S = svd.singularValues();
    int max_rank = static_cast<int>(S.size());
    rank = (std::min)(rank, max_rank);
    U_out = svd.matrixU().leftCols(rank);
    S_out = S.head(rank);
    V_out = svd.matrixV().leftCols(rank);
}

static int findElbow(const Eigen::VectorXd& sigma) {
    int n = static_cast<int>(sigma.size());
    if (n <= 2) return n;
    double max_curvature = -1.0;
    int elbow = 1;
    for (int i = 1; i < n - 1; ++i) {
        double s_prev = std::log((std::max)(sigma(i-1), 1e-300));
        double s_curr = std::log((std::max)(sigma(i),   1e-300));
        double s_next = std::log((std::max)(sigma(i+1), 1e-300));
        double d1 = s_curr - s_prev;
        double d2 = s_next - 2*s_curr + s_prev;
        double curvature = std::abs(d2) / std::pow(1.0 + d1*d1, 1.5);
        if (curvature > max_curvature) {
            max_curvature = curvature;
            elbow = i + 1;
        }
    }
    return elbow;
}

static int rankForEnergy(const Eigen::VectorXd& sigma, double threshold) {
    double total = sigma.squaredNorm();
    double cumul = 0.0;
    for (int i = 0; i < sigma.size(); ++i) {
        cumul += sigma(i) * sigma(i);
        if (cumul / total >= threshold)
            return i + 1;
    }
    return static_cast<int>(sigma.size());
}

static int autoRank(const Eigen::VectorXd& sigma, double threshold = 0.9999) {
    return rankForEnergy(sigma, threshold);
}

DMDcResult DMDc::compute(int rank_r, int rank_p) const {
    // Step 1: augmented matrix Omega = [X; U]
    Eigen::MatrixXd Omega(n_ + l_, m_);
    Omega.topRows(n_)    = X_;
    Omega.bottomRows(l_) = U_;

    // Step 2: SVD of Omega
    Eigen::BDCSVD<Eigen::MatrixXd> svd_omega(Omega, Eigen::ComputeThinU | Eigen::ComputeThinV);
    const Eigen::VectorXd& sig_omega = svd_omega.singularValues();

    int p = (rank_p > 0) ? (std::min)(rank_p, static_cast<int>(sig_omega.size()))
                         : autoRank(sig_omega);

    Eigen::MatrixXd U_tilde = svd_omega.matrixU().leftCols(p);
    Eigen::VectorXd S_tilde = sig_omega.head(p);
    Eigen::MatrixXd V_tilde = svd_omega.matrixV().leftCols(p);

    // Step 3: SVD of X'
    Eigen::MatrixXd U_hat, V_hat;
    Eigen::VectorXd S_hat;
    truncatedSVD(Xp_, rank_r, U_hat, S_hat, V_hat);
    int r = static_cast<int>(S_hat.size());

    // Step 4: reduced operators
    Eigen::MatrixXd U1 = U_tilde.topRows(n_);
    Eigen::MatrixXd U2 = U_tilde.bottomRows(l_);

    Eigen::MatrixXd S_tilde_inv = S_tilde.cwiseInverse().asDiagonal();
    Eigen::MatrixXd M = Xp_ * V_tilde * S_tilde_inv;

    Eigen::MatrixXd A_tilde = U_hat.transpose() * M * U1.transpose() * U_hat;
    Eigen::MatrixXd B_tilde = U_hat.transpose() * M * U2.transpose();

    // Step 5: eigendecomposition
    Eigen::EigenSolver<Eigen::MatrixXd> eig(A_tilde);
    Eigen::VectorXcd Lambda = eig.eigenvalues();
    Eigen::MatrixXcd W      = eig.eigenvectors();

    // Step 6: dynamic modes
    Eigen::MatrixXd MU1U = M * U1.transpose() * U_hat;
    Eigen::MatrixXcd Phi  = MU1U.cast<std::complex<double> >() * W;

    DMDcResult res;
    res.Phi          = Phi;
    res.eigenvalues  = Lambda;
    res.W            = W;
    res.A_tilde      = A_tilde;
    res.B_tilde      = B_tilde;
    res.U_hat        = U_hat;
    res.rank_p       = p;
    res.rank_r       = r;

    std::cout << "[DMDc] Done (rank_p=" << p << ", rank_r=" << r << ")\n";
    return res;
}

Eigen::MatrixXd DMDc::predict(const DMDcResult& res,
                               const Eigen::VectorXd& x0,
                               const Eigen::MatrixXd& U_future) const {
    int steps = static_cast<int>(U_future.cols());
    Eigen::VectorXd x_r = res.U_hat.transpose() * x0;

    Eigen::MatrixXd X_pred(n_, steps);
    for (int k = 0; k < steps; ++k) {
        x_r = res.A_tilde * x_r + res.B_tilde * U_future.col(k);
        X_pred.col(k) = res.U_hat * x_r;
    }
    return X_pred;
}

SVDAnalysis DMDc::analyzeSVD() const {
    Eigen::BDCSVD<Eigen::MatrixXd> svd(Xp_, Eigen::ComputeThinU | Eigen::ComputeThinV);
    const Eigen::VectorXd& sigma = svd.singularValues();
    int n_sv = static_cast<int>(sigma.size());

    SVDAnalysis sa;
    sa.singular_values = sigma;

    double total_energy = sigma.squaredNorm();
    sa.energy_ratio.resize(n_sv);
    sa.energy_per_mode.resize(n_sv);
    double cumul = 0.0;
    for (int i = 0; i < n_sv; ++i) {
        sa.energy_per_mode(i) = (sigma(i) * sigma(i)) / total_energy;
        cumul += sigma(i) * sigma(i);
        sa.energy_ratio(i) = cumul / total_energy;
    }

    sa.r_99   = rankForEnergy(sigma, 0.99);
    sa.r_999  = rankForEnergy(sigma, 0.999);
    sa.r_9999 = rankForEnergy(sigma, 0.9999);
    sa.recommended_r = findElbow(sigma);

    return sa;
}
