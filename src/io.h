#pragma once
#include <Eigen/Dense>
#include <string>
#include <vector>

namespace io {

struct SnapshotData {
    Eigen::MatrixXd T;       // temperature  n_nodes x n_times
    Eigen::MatrixXd Ux;      // x-disp       n_nodes x n_times
    Eigen::MatrixXd Uy;      // y-disp       n_nodes x n_times
    std::vector<double> times;
    Eigen::VectorXd node_X;
    Eigen::VectorXd node_Y;
    int n_nodes;
    int n_times;
};

SnapshotData readData(const std::string& filepath);

void writeCSV(const std::string& filepath, const Eigen::MatrixXd& matrix);

void writeResultCSV(const std::string& filepath,
                    const SnapshotData& data,
                    const Eigen::MatrixXd& T_pred,
                    const Eigen::MatrixXd& Ux_pred,
                    const Eigen::MatrixXd& Uy_pred);

} // namespace io
