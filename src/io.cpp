#include "io.h"
#include <fstream>
#include <sstream>
#include <iostream>
#include <iomanip>
#include <stdexcept>
#include <algorithm>
#include <map>

namespace io {

SnapshotData readData(const std::string& filepath) {
    std::ifstream file(filepath);
    if (!file.is_open())
        throw std::runtime_error("Cannot open file: " + filepath);

    std::string header;
    std::getline(file, header);

    struct Row { double x, y, t_fom, ux_fom, uy_fom; };

    std::map<double, std::map<int, Row> > data;
    std::string line;
    int line_count = 0;

    while (std::getline(file, line)) {
        if (!line.empty() && line.back() == '\r')
            line.pop_back();
        if (line.empty()) continue;

        std::istringstream ss(line);
        std::string token;
        std::vector<std::string> tokens;
        while (std::getline(ss, token, ','))
            tokens.push_back(token);

        if (tokens.size() < 7) continue;

        double time_val = std::stod(tokens[0]);
        int    node_id  = std::stoi(tokens[1]);
        Row r;
        r.x      = std::stod(tokens[2]);
        r.y      = std::stod(tokens[3]);
        r.t_fom  = std::stod(tokens[4]);
        r.ux_fom = std::stod(tokens[5]);
        r.uy_fom = std::stod(tokens[6]);

        data[time_val][node_id] = r;
        ++line_count;
    }

    int n_times = static_cast<int>(data.size());
    int n_nodes = static_cast<int>(data.begin()->second.size());

    std::cout << "[io] Loaded " << filepath << "\n"
              << "     rows: " << line_count << "\n"
              << "     nodes: " << n_nodes << "\n"
              << "     timesteps: " << n_times << "\n";

    SnapshotData sd;
    sd.n_nodes = n_nodes;
    sd.n_times = n_times;
    sd.T.resize(n_nodes, n_times);
    sd.Ux.resize(n_nodes, n_times);
    sd.Uy.resize(n_nodes, n_times);
    sd.node_X.resize(n_nodes);
    sd.node_Y.resize(n_nodes);

    int t_idx = 0;
    for (std::map<double, std::map<int, Row> >::iterator it = data.begin();
         it != data.end(); ++it) {
        sd.times.push_back(it->first);
        std::map<int, Row>& node_map = it->second;

        if (static_cast<int>(node_map.size()) != n_nodes)
            throw std::runtime_error("Inconsistent node count at timestep");

        int n_idx = 0;
        for (std::map<int, Row>::iterator nit = node_map.begin();
             nit != node_map.end(); ++nit) {
            Row& r = nit->second;
            sd.T(n_idx, t_idx)  = r.t_fom;
            sd.Ux(n_idx, t_idx) = r.ux_fom;
            sd.Uy(n_idx, t_idx) = r.uy_fom;
            if (t_idx == 0) {
                sd.node_X(n_idx) = r.x;
                sd.node_Y(n_idx) = r.y;
            }
            ++n_idx;
        }
        ++t_idx;
    }

    std::cout << "     times: [";
    for (int i = 0; i < n_times; ++i) {
        if (i > 0) std::cout << ", ";
        std::cout << sd.times[i];
    }
    std::cout << "]\n";

    return sd;
}

void writeCSV(const std::string& filepath, const Eigen::MatrixXd& matrix) {
    std::ofstream file(filepath);
    if (!file.is_open())
        throw std::runtime_error("Cannot write file: " + filepath);

    file << std::setprecision(15);
    for (int i = 0; i < matrix.rows(); ++i) {
        for (int j = 0; j < matrix.cols(); ++j) {
            if (j > 0) file << ',';
            file << matrix(i, j);
        }
        file << '\n';
    }
    std::cout << "[io] Wrote " << filepath
              << " (" << matrix.rows() << " x " << matrix.cols() << ")\n";
}

void writeResultCSV(const std::string& filepath,
                    const SnapshotData& data,
                    const Eigen::MatrixXd& T_pred,
                    const Eigen::MatrixXd& Ux_pred,
                    const Eigen::MatrixXd& Uy_pred) {
    std::ofstream file(filepath);
    if (!file.is_open())
        throw std::runtime_error("Cannot write file: " + filepath);

    file << std::setprecision(15);
    file << "Time,NodeID,X,Y,T_FOM,Ux_FOM,Uy_FOM,T_DMDc,Ux_DMDc,Uy_DMDc,Err_T,Err_U\n";

    int n_pred_times = static_cast<int>(T_pred.cols());

    for (int t = 0; t < n_pred_times; ++t) {
        int t_orig = t + 1;
        double time_val = data.times[t_orig];

        for (int n = 0; n < data.n_nodes; ++n) {
            double t_fom  = data.T(n, t_orig);
            double ux_fom = data.Ux(n, t_orig);
            double uy_fom = data.Uy(n, t_orig);

            double t_dmdc  = T_pred(n, t);
            double ux_dmdc = Ux_pred(n, t);
            double uy_dmdc = Uy_pred(n, t);

            double err_t = std::abs(t_dmdc - t_fom) /
                           (std::max)(std::abs(t_fom), 1e-30);
            double err_u = std::sqrt(
                (ux_dmdc - ux_fom) * (ux_dmdc - ux_fom) +
                (uy_dmdc - uy_fom) * (uy_dmdc - uy_fom)) /
                (std::max)(std::sqrt(ux_fom*ux_fom + uy_fom*uy_fom), 1e-30);

            file << time_val << ',' << n << ','
                 << data.node_X(n) << ',' << data.node_Y(n) << ','
                 << t_fom << ',' << ux_fom << ',' << uy_fom << ','
                 << t_dmdc << ',' << ux_dmdc << ',' << uy_dmdc << ','
                 << err_t << ',' << err_u << '\n';
        }
    }
    std::cout << "[io] Wrote result " << filepath << " ("
              << n_pred_times << " timesteps x " << data.n_nodes << " nodes)\n";
}

} // namespace io
