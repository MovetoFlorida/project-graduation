#pragma once
#include <Eigen/Dense>

// ============================================================
//  DMDc - Dynamic Mode Decomposition with control
//  Reference: Proctor, Brunton & Kutz (2014)
// ============================================================

// SVD analysis result (for choosing optimal truncation rank r)
struct SVDAnalysis {
    Eigen::VectorXd singular_values;
    Eigen::VectorXd energy_ratio;
    Eigen::VectorXd energy_per_mode;
    int recommended_r;
    int r_99;
    int r_999;
    int r_9999;
};

struct DMDcResult {
    Eigen::MatrixXcd Phi;          // Dynamic modes               (n x r)
    Eigen::VectorXcd eigenvalues;  // Discrete-time eigenvalues   (r)
    Eigen::MatrixXcd W;            // Eigenvectors of A_tilde     (r x r)
    Eigen::MatrixXd  A_tilde;     // Reduced dynamics operator    (r x r)
    Eigen::MatrixXd  B_tilde;     // Reduced control operator     (r x l)
    Eigen::MatrixXd  U_hat;       // Output SVD left sing. vecs   (n x r)
    int rank_p;
    int rank_r;
};

class DMDc {
public:
    DMDc(const Eigen::MatrixXd& X,
         const Eigen::MatrixXd& Xp,
         const Eigen::MatrixXd& U);

    DMDcResult compute(int rank_r, int rank_p = -1) const;

    Eigen::MatrixXd predict(const DMDcResult& res,
                            const Eigen::VectorXd& x0,
                            const Eigen::MatrixXd& U_future) const;

    SVDAnalysis analyzeSVD() const;

private:
    Eigen::MatrixXd X_, Xp_, U_;
    int n_;
    int l_;
    int m_;
};
