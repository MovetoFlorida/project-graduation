#include <iostream>
#include <vector>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <algorithm>
#include <map>
#include <chrono>

// libROM headers
#include "linalg/Matrix.h"
#include "linalg/Vector.h"
#include "linalg/BasisGenerator.h"
#include "hyperreduction/DEIM.h" 

extern "C" void dgesv_(int* n, int* nrhs, double* a, int* lda, int* ipiv, double* b, int* ldb, int* info);

using namespace std;
using namespace CAROM;

// ==========================================
// 1. 热力学耦合参数字典 (Table 1)
// ==========================================
struct ThermoMechanicalParams {
    std::vector<double> T_data = {20.0, 100.0, 200.0, 300.0, 400.0, 500.0, 600.0};
    std::vector<double> rho_data   = {7820.0, 7800.0, 7780.0, 7750.0, 7720.0, 7690.0, 7640.0};
    std::vector<double> k_data     = {23.1, 24.6, 25.8, 26.6, 27.3, 28.4, 30.0};
    std::vector<double> c_data     = {457.0, 494.0, 522.0, 553.0, 602.0, 681.0, 796.0};
    std::vector<double> E_data     = {209.9, 205.3, 198.1, 190.3, 182.2, 169.1, 137.7};
    std::vector<double> nu_data    = {0.285, 0.287, 0.290, 0.294, 0.299, 0.305, 0.311};
    std::vector<double> alpha_data = {1.02, 1.11, 1.16, 1.19, 1.21, 1.23, 1.25};

    double T_ref = 20.0;

    double interpolate(double T, const std::vector<double>& y_data) const {
        if (T <= T_data.front()) return y_data.front();
        if (T >= T_data.back())  return y_data.back();
        for (size_t i = 0; i < T_data.size() - 1; ++i) {
            if (T >= T_data[i] && T <= T_data[i+1]) {
                double ratio = (T - T_data[i]) / (T_data[i+1] - T_data[i]);
                return y_data[i] + ratio * (y_data[i+1] - y_data[i]);
            }
        }
        return y_data.back();
    }
    double get_rho(double T) const   { return interpolate(T, rho_data); }
    double get_k(double T) const     { return interpolate(T, k_data); }
    double get_c(double T) const     { return interpolate(T, c_data); }
    double get_E(double T) const     { return interpolate(T, E_data) * 1e9; }   
    double get_nu(double T) const    { return interpolate(T, nu_data); }
    double get_alpha(double T) const { return interpolate(T, alpha_data) * 1e-5; } 
};
ThermoMechanicalParams params;

// ==========================================
// 2. LAPACK 求解器
// ==========================================
void solve_lapack(Matrix& A, Vector& b, Vector& result) {
    int n = A.numRows(); int nrhs = 1; int info;
    vector<int> ipiv(n);
    vector<double> a_data(n * n), b_data(n);
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i) a_data[j * n + i] = A.item(i, j);
    for (int i = 0; i < n; ++i) b_data[i] = b.item(i);
    dgesv_(&n, &nrhs, a_data.data(), &n, ipiv.data(), b_data.data(), &n, &info);
    if (info != 0) { cerr << "LAPACK failed" << endl; exit(1); }
    for (int i = 0; i < n; ++i) result.item(i) = b_data[i];
}

// ==========================================
// 3. 耦合有限元模型与矩阵压缩
// ==========================================
class CoupledThermalFEM {
public:
    int n_nodes, n_dofs_u;
    struct Node { double x, y; bool is_top; bool is_bottom; };
    vector<Node> nodes;
    struct Element { int n1, n2, n3; };
    vector<Element> elements;
    struct MatrixLocation { int row, col; };
    vector<MatrixLocation> L_indices; 

    vector<vector<int>> cache_K_elements;
    vector<vector<int>> cache_C_elements;

    CoupledThermalFEM() {
        load_mesh(); 
        build_sparsity_pattern();
    }

    void load_mesh() {
        int nx = 50, ny = 100; 
        double width = 0.03, height = 0.14; 
        for (int j = 0; j <= ny; ++j) {
            for (int i = 0; i <= nx; ++i) {
                bool is_top = (j == ny);
                bool is_bottom = (j == 0);
                nodes.push_back({ i * (width / nx), j * (height / ny), is_top, is_bottom });
            }
        }
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                int n1 = j * (nx + 1) + i; int n2 = n1 + 1;
                int n3 = (j + 1) * (nx + 1) + i; int n4 = n3 + 1;
                elements.push_back({ n1, n2, n3 });
                elements.push_back({ n2, n4, n3 });
            }
        }
        n_nodes = nodes.size(); n_dofs_u = n_nodes * 2; 
    }

    void build_sparsity_pattern() {
        vector<vector<bool>> is_nonzero(n_nodes, vector<bool>(n_nodes, false));
        for (const auto& el : elements) {
            int idx[3] = { el.n1, el.n2, el.n3 };
            for(int i=0; i<3; ++i) {
                for(int j=0; j<3; ++j) {
                    if (idx[i] <= idx[j]) is_nonzero[idx[i]][idx[j]] = true;
                }
            }
        }
        for(int i=0; i<n_nodes; ++i) {
            for(int j=i; j<n_nodes; ++j) {
                if(is_nonzero[i][j]) L_indices.push_back({i, j});
            }
        }
    }

    void matrix_to_compact_vector(const Matrix& M, Vector& V) {
        for(size_t k = 0; k < L_indices.size(); ++k) V.item(k) = M.item(L_indices[k].row, L_indices[k].col);
    }

    void assemble_matrices_global(const Vector& T_k, Matrix& C, Matrix& K) {
        for (int i = 0; i < n_nodes; ++i) {
            for (int j = 0; j < n_nodes; ++j) { C.item(i, j) = 0.0; K.item(i, j) = 0.0; }
        }
        for (const auto& el : elements) {
            int idx[3] = { el.n1, el.n2, el.n3 };
            double x[3], y[3], t_vals[3];
            for (int k = 0; k < 3; ++k) {
                x[k] = nodes[idx[k]].x; y[k] = nodes[idx[k]].y; t_vals[k] = T_k.item(idx[k]);
            }
            double Area = 0.5 * abs(x[0]*(y[1]-y[2]) + x[1]*(y[2]-y[0]) + x[2]*(y[0]-y[1]));
            double T_avg = (t_vals[0] + t_vals[1] + t_vals[2]) / 3.0;
            double k_val = params.get_k(T_avg);
            double rho_c = params.get_rho(T_avg) * params.get_c(T_avg);
            double c_diag = rho_c * Area / 6.0; double c_off  = rho_c * Area / 12.0;
            double b[3] = { y[1]-y[2], y[2]-y[0], y[0]-y[1] };
            double c[3] = { x[2]-x[1], x[0]-x[2], x[1]-x[0] };
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) {
                    K.item(idx[i], idx[j]) += (k_val / (4.0 * Area)) * (b[i]*b[j] + c[i]*c[j]);
                    C.item(idx[i], idx[j]) += (i == j) ? c_diag : c_off;
                }
            }
        }
    }

    void assemble_mechanical(const Vector& T_k, Matrix& K_U, Vector& F_th) {
        for (int i = 0; i < n_dofs_u; ++i) {
            F_th.item(i) = 0.0;
            for (int j = 0; j < n_dofs_u; ++j) K_U.item(i, j) = 0.0;
        }
        for (const auto& el : elements) {
            int idx[3] = { el.n1, el.n2, el.n3 };
            double x[3], y[3], T_avg = 0;
            for (int k = 0; k < 3; ++k) {
                x[k] = nodes[idx[k]].x; y[k] = nodes[idx[k]].y; T_avg += T_k.item(idx[k]);
            }
            T_avg /= 3.0;
            double Area = 0.5 * abs(x[0]*(y[1]-y[2]) + x[1]*(y[2]-y[0]) + x[2]*(y[0]-y[1]));
            double c1 = params.get_E(T_avg) / (1.0 - params.get_nu(T_avg) * params.get_nu(T_avg));
            double D[3][3] = { {c1, c1 * params.get_nu(T_avg), 0}, {c1 * params.get_nu(T_avg), c1, 0}, {0, 0, c1 * (1.0 - params.get_nu(T_avg)) / 2.0} };
            double b[3] = { y[1]-y[2], y[2]-y[0], y[0]-y[1] };
            double c[3] = { x[2]-x[1], x[0]-x[2], x[1]-x[0] };
            double B[3][6] = {0};
            for (int i = 0; i < 3; ++i) {
                B[0][i*2] = b[i]/(2.0*Area); B[1][i*2+1] = c[i]/(2.0*Area);
                B[2][i*2] = c[i]/(2.0*Area); B[2][i*2+1] = b[i]/(2.0*Area);
            }
            double dTemp = T_avg - params.T_ref;
            double eps_th[3] = { params.get_alpha(T_avg) * dTemp, params.get_alpha(T_avg) * dTemp, 0.0 };
            double sigma_th[3] = {0};
            for (int i=0; i<3; ++i) for (int j=0; j<3; ++j) sigma_th[i] += D[i][j] * eps_th[j];
            for (int i = 0; i < 6; ++i) {
                int global_i = idx[i/2] * 2 + (i%2);
                double f_val = 0;
                for (int k = 0; k < 3; ++k) f_val += B[k][i] * sigma_th[k];
                F_th.item(global_i) += f_val * Area;
                for (int j = 0; j < 6; ++j) {
                    int global_j = idx[j/2] * 2 + (j%2);
                    double k_val = 0;
                    for (int m = 0; m < 3; ++m) for (int n = 0; n < 3; ++n) k_val += B[m][i] * D[m][n] * B[n][j];
                    K_U.item(global_i, global_j) += k_val * Area;
                }
            }
        }
    }

    void assemble_mechanical_reduced(const Vector& T_k, const Matrix& Phi_U, Matrix& K_U_red, Vector& F_th_red) {
        int num_modes = Phi_U.numColumns();
        for(int i=0; i<num_modes; ++i) {
            F_th_red.item(i) = 0.0;
            for(int j=0; j<num_modes; ++j) K_U_red.item(i, j) = 0.0;
        }

        for (const auto& el : elements) {
            int idx[3] = { el.n1, el.n2, el.n3 };
            int dofs[6] = { idx[0]*2, idx[0]*2+1, idx[1]*2, idx[1]*2+1, idx[2]*2, idx[2]*2+1 };
            
            double x[3], y[3], T_avg = 0;
            for (int k = 0; k < 3; ++k) {
                x[k] = nodes[idx[k]].x; y[k] = nodes[idx[k]].y; T_avg += T_k.item(idx[k]);
            }
            T_avg /= 3.0;
            double Area = 0.5 * abs(x[0]*(y[1]-y[2]) + x[1]*(y[2]-y[0]) + x[2]*(y[0]-y[1]));
            
            double c1 = params.get_E(T_avg) / (1.0 - params.get_nu(T_avg) * params.get_nu(T_avg));
            double D[3][3] = { {c1, c1 * params.get_nu(T_avg), 0}, {c1 * params.get_nu(T_avg), c1, 0}, {0, 0, c1 * (1.0 - params.get_nu(T_avg)) / 2.0} };
            double b[3] = { y[1]-y[2], y[2]-y[0], y[0]-y[1] }; double c[3] = { x[2]-x[1], x[0]-x[2], x[1]-x[0] };
            double B[3][6] = {0};
            for (int i = 0; i < 3; ++i) {
                B[0][i*2] = b[i]/(2.0*Area); B[1][i*2+1] = c[i]/(2.0*Area);
                B[2][i*2] = c[i]/(2.0*Area); B[2][i*2+1] = b[i]/(2.0*Area);
            }
            double dTemp = T_avg - params.T_ref;
            double eps_th[3] = { params.get_alpha(T_avg) * dTemp, params.get_alpha(T_avg) * dTemp, 0.0 };
            double sigma_th[3] = {0};
            for (int i=0; i<3; ++i) for (int j=0; j<3; ++j) sigma_th[i] += D[i][j] * eps_th[j];

            double K_local[6][6] = {0}; double F_local[6] = {0};
            for (int i = 0; i < 6; ++i) {
                for (int k = 0; k < 3; ++k) F_local[i] += B[k][i] * sigma_th[k] * Area;
                for (int j = 0; j < 6; ++j) {
                    for (int m = 0; m < 3; ++m) for (int n = 0; n < 3; ++n) 
                        K_local[i][j] += B[m][i] * D[m][n] * B[n][j] * Area;
                }
            }

            for(int r1=0; r1<num_modes; ++r1) {
                double phi_T_F = 0;
                for(int i=0; i<6; ++i) phi_T_F += Phi_U.item(dofs[i], r1) * F_local[i];
                F_th_red.item(r1) += phi_T_F;

                for(int r2=0; r2<num_modes; ++r2) {
                    double phi_K_phi = 0;
                    for(int i=0; i<6; ++i) {
                        double K_phi = 0;
                        for(int j=0; j<6; ++j) K_phi += K_local[i][j] * Phi_U.item(dofs[j], r2);
                        phi_K_phi += Phi_U.item(dofs[i], r1) * K_phi;
                    }
                    K_U_red.item(r1, r2) += phi_K_phi;
                }
            }
        }
    }

    void precompute_deim_elements(const vector<int>& deim_idx_K, const vector<int>& deim_idx_C) {
        cache_K_elements.resize(deim_idx_K.size());
        for(size_t m=0; m<deim_idx_K.size(); ++m) {
            int tr = L_indices[deim_idx_K[m]].row, tc = L_indices[deim_idx_K[m]].col;
            for (size_t e = 0; e < elements.size(); ++e) {
                int idx[3] = { elements[e].n1, elements[e].n2, elements[e].n3 };
                if((idx[0]==tr||idx[1]==tr||idx[2]==tr) && (idx[0]==tc||idx[1]==tc||idx[2]==tc)) 
                    cache_K_elements[m].push_back(e);
            }
        }
        cache_C_elements.resize(deim_idx_C.size());
        for(size_t m=0; m<deim_idx_C.size(); ++m) {
            int tr = L_indices[deim_idx_C[m]].row, tc = L_indices[deim_idx_C[m]].col;
            for (size_t e = 0; e < elements.size(); ++e) {
                int idx[3] = { elements[e].n1, elements[e].n2, elements[e].n3 };
                if((idx[0]==tr||idx[1]==tr||idx[2]==tr) && (idx[0]==tc||idx[1]==tc||idx[2]==tc)) 
                    cache_C_elements[m].push_back(e);
            }
        }
    }

    void assemble_matrices_local_deim(const Vector& T_k, const vector<int>& deim_idx_K, 
                                      const vector<int>& deim_idx_C, Vector& VK_sub, Vector& VC_sub) {
        for(size_t m=0; m<deim_idx_K.size(); ++m) {
            int tr = L_indices[deim_idx_K[m]].row, tc = L_indices[deim_idx_K[m]].col;
            double val_K = 0.0;
            for (int e : cache_K_elements[m]) {
                const auto& el = elements[e]; int idx[3] = { el.n1, el.n2, el.n3 };
                double Area = 0.5 * abs(nodes[idx[0]].x*(nodes[idx[1]].y-nodes[idx[2]].y) + nodes[idx[1]].x*(nodes[idx[2]].y-nodes[idx[0]].y) + nodes[idx[2]].x*(nodes[idx[0]].y-nodes[idx[1]].y));
                double k_val = params.get_k((T_k.item(idx[0])+T_k.item(idx[1])+T_k.item(idx[2]))/3.0);
                double b[3] = { nodes[idx[1]].y-nodes[idx[2]].y, nodes[idx[2]].y-nodes[idx[0]].y, nodes[idx[0]].y-nodes[idx[1]].y };
                double c[3] = { nodes[idx[2]].x-nodes[idx[1]].x, nodes[idx[0]].x-nodes[idx[2]].x, nodes[idx[1]].x-nodes[idx[0]].x };
                int lr = (idx[0]==tr)?0:(idx[1]==tr)?1:2; int lc = (idx[0]==tc)?0:(idx[1]==tc)?1:2;
                val_K += (k_val / (4.0 * Area)) * (b[lr]*b[lc] + c[lr]*c[lc]);
            }
            VK_sub.item(m) = val_K;
        }
        for(size_t m=0; m<deim_idx_C.size(); ++m) {
            int tr = L_indices[deim_idx_C[m]].row, tc = L_indices[deim_idx_C[m]].col;
            double val_C = 0.0;
            for (int e : cache_C_elements[m]) {
                const auto& el = elements[e]; int idx[3] = { el.n1, el.n2, el.n3 };
                double Area = 0.5 * abs(nodes[idx[0]].x*(nodes[idx[1]].y-nodes[idx[2]].y) + nodes[idx[1]].x*(nodes[idx[2]].y-nodes[idx[0]].y) + nodes[idx[2]].x*(nodes[idx[0]].y-nodes[idx[1]].y));
                double rho_c = params.get_rho((T_k.item(idx[0])+T_k.item(idx[1])+T_k.item(idx[2]))/3.0) * params.get_c((T_k.item(idx[0])+T_k.item(idx[1])+T_k.item(idx[2]))/3.0);
                val_C += (tr == tc) ? (rho_c * Area / 6.0) : (rho_c * Area / 12.0);
            }
            VC_sub.item(m) = val_C;
        }
    }
};

// ==========================================
// 4. 输出数据与误差计算 (CSV 导出)
// ==========================================
void export_coupled_results(const Matrix& T_fom, const Matrix& U_fom, 
                            const Matrix& T_rom, const Matrix& U_rom, 
                            const CoupledThermalFEM& mesh, int steps, double dt) {
    ofstream file("thermo_mech_results.csv");
    file << "Time,NodeID,X,Y,T_FOM,Ux_FOM,Uy_FOM,T_ROM,Ux_ROM,Uy_ROM,Err_T,Err_U\n";
    cout << "\n=== Exporting Coupled Results to CSV ===" << endl;

    for (int t = 0; t < steps; ++t) { 
        if (t % 5 != 0 && t != steps - 1) continue;

        double l2_norm_T_fom = 0.0, l2_norm_U_fom = 0.0;
        for (int i = 0; i < mesh.n_nodes; ++i) {
            double tf = T_fom.item(i, t); double uxf = U_fom.item(i*2, t); double uyf = U_fom.item(i*2+1, t);
            l2_norm_T_fom += tf * tf; l2_norm_U_fom += (uxf * uxf + uyf * uyf);
        }
        l2_norm_T_fom = sqrt(l2_norm_T_fom); l2_norm_U_fom = sqrt(l2_norm_U_fom);

        for (int i = 0; i < mesh.n_nodes; ++i) {
            double tf = T_fom.item(i, t); double tr = T_rom.item(i, t);
            double uxf = U_fom.item(i*2, t); double uxr = U_rom.item(i*2, t);
            double uyf = U_fom.item(i*2+1, t); double uyr = U_rom.item(i*2+1, t);
            
            double err_t_node = abs(tf - tr) / (l2_norm_T_fom + 1e-16);
            double err_u_node = sqrt(pow(uxf-uxr, 2) + pow(uyf-uyr, 2)) / (l2_norm_U_fom + 1e-16);

            file << fixed << setprecision(6) << (t + 1) * dt << "," << i << "," 
                 << mesh.nodes[i].x << "," << mesh.nodes[i].y << ","
                 << scientific << tf << "," << uxf << "," << uyf << ","
                 << tr << "," << uxr << "," << uyr << ","
                 << err_t_node << "," << err_u_node << "\n";
        }
    }
    file.close();
}

// ==========================================
// 5. 主程序
// ==========================================
int main() {
    CoupledThermalFEM mesh; 
    double total_time = 1000.0;
    double dt = 20.0; 
    int steps = total_time / dt;
    double gamma = 1.0; 
    double epsilon = 1e-4; 
    double penalty = 1e8; // 工业级罚函数权重

    int compact_dim = mesh.L_indices.size();
    cout << "Nodes: " << mesh.n_nodes << " | U DOFs: " << mesh.n_dofs_u << " | Compact Dim: " << compact_dim << endl;

    Matrix T_fom_history(mesh.n_nodes, steps, false), U_fom_history(mesh.n_dofs_u, steps, false);
    Matrix T_rom_history(mesh.n_nodes, steps, false), U_rom_history(mesh.n_dofs_u, steps, false); 

    double time_fom_assembly = 0.0, time_fom_solve = 0.0;
    double time_rom_assembly = 0.0, time_rom_solve = 0.0;

    CAROM::Options svd_opts(compact_dim, steps);
    CAROM::BasisGenerator svd_gen_K(svd_opts, false, "basis_K"), svd_gen_C(svd_opts, false, "basis_C");
    CAROM::Options svd_opts_T(mesh.n_nodes, steps), svd_opts_U(mesh.n_dofs_u, steps);
    CAROM::BasisGenerator svd_gen_T(svd_opts_T, false, "basis_T"), svd_gen_U(svd_opts_U, false, "basis_U");

    Vector T_prev(mesh.n_nodes, false);
    for (int i = 0; i < mesh.n_nodes; ++i) T_prev.item(i) = 20.0;

    cout << "\n=== 1. Offline FOM Phase (Collecting Snapshots) ===" << endl;
    for (int step = 1; step <= steps; ++step) {
        double current_time = step * dt;
        double T_top_target = 20.0 + (600.0 - 20.0) / 1000.0 * current_time;

        Vector T_k = T_prev; 
        int iter = 0;
        Matrix C_k(mesh.n_nodes, mesh.n_nodes, false), K_k(mesh.n_nodes, mesh.n_nodes, false);

        while (iter < 10) {
            auto start_asm = std::chrono::high_resolution_clock::now();
            mesh.assemble_matrices_global(T_k, C_k, K_k);
            auto end_asm = std::chrono::high_resolution_clock::now();
            time_fom_assembly += std::chrono::duration<double>(end_asm - start_asm).count();

            Vector R(mesh.n_nodes, false); Matrix J(mesh.n_nodes, mesh.n_nodes, false); 
            double residual_norm = 0.0;

            for (int i = 0; i < mesh.n_nodes; ++i) {
                double C_Tk = 0, C_Tprev = 0, K_Tk = 0;
                for (int j = 0; j < mesh.n_nodes; ++j) {
                    C_Tk += C_k.item(i, j) * T_k.item(j); C_Tprev += C_k.item(i, j) * T_prev.item(j); K_Tk += K_k.item(i, j) * T_k.item(j);
                    J.item(i, j) = C_k.item(i, j) / dt + K_k.item(i, j); 
                }
                
                // 此时 R 中存放的是真实的纯物理不平衡热流
                R.item(i) = (C_Tprev - C_Tk) / dt - K_Tk;
                
                // 【核心逻辑】：在加上罚函数前，统计真实物理残差
                if (!mesh.nodes[i].is_top && !mesh.nodes[i].is_bottom) {
                    residual_norm += R.item(i) * R.item(i);
		}
                
                // 【核心逻辑】：应用罚函数法处理边界
                if (mesh.nodes[i].is_top) { 
                    R.item(i) += penalty * (T_top_target - T_k.item(i)); 
                    J.item(i, i) += penalty; 
                } else if (mesh.nodes[i].is_bottom) { 
                    R.item(i) += penalty * (20.0 - T_k.item(i)); 
                    J.item(i, i) += penalty; 
                }
            }
            residual_norm = sqrt(residual_norm);

            Vector dT(mesh.n_nodes, false);
            auto start_solve = std::chrono::high_resolution_clock::now();
            solve_lapack(J, R, dT);
            auto end_solve = std::chrono::high_resolution_clock::now();
            time_fom_solve += std::chrono::duration<double>(end_solve - start_solve).count();

            double norm_dT = 0.0;
            for (int i = 0; i < mesh.n_nodes; ++i) { 
                T_k.item(i) += gamma * dT.item(i); 
                norm_dT += dT.item(i) * dT.item(i); 
            }
            norm_dT = sqrt(norm_dT);
            iter++;
            
            // 【终极判据】：物理残差准则 + 数学增量准则 必须同时达标
            if (residual_norm < epsilon && norm_dT < epsilon) break;
        }
        for (int i = 0; i < mesh.n_nodes; ++i) T_fom_history.item(i, step - 1) = T_k.item(i);
        svd_gen_T.takeSample(T_k.getData(), true); 

        Matrix K_U(mesh.n_dofs_u, mesh.n_dofs_u, false); Vector F_th(mesh.n_dofs_u, false);
        auto start_mech_asm = std::chrono::high_resolution_clock::now();
        mesh.assemble_mechanical(T_k, K_U, F_th);
        auto end_mech_asm = std::chrono::high_resolution_clock::now();
        time_fom_assembly += std::chrono::duration<double>(end_mech_asm - start_mech_asm).count();

        for (int i = 0; i < mesh.n_nodes; ++i) {
            if (mesh.nodes[i].x < 1e-9) {
                int dx = i*2, dy = i*2+1;
                for (int j = 0; j < mesh.n_dofs_u; ++j) { K_U.item(dx, j) = 0.0; K_U.item(dy, j) = 0.0; }
                K_U.item(dx, dx) = 1.0; K_U.item(dy, dy) = 1.0; F_th.item(dx) = 0.0; F_th.item(dy) = 0.0;
            }
        }
        Vector U_fom(mesh.n_dofs_u, false);
        auto start_mech_solve = std::chrono::high_resolution_clock::now();
        solve_lapack(K_U, F_th, U_fom);
        auto end_mech_solve = std::chrono::high_resolution_clock::now();
        time_fom_solve += std::chrono::duration<double>(end_mech_solve - start_mech_solve).count();
        
        for (int i = 0; i < mesh.n_dofs_u; ++i) U_fom_history.item(i, step - 1) = U_fom.item(i);
        svd_gen_U.takeSample(U_fom.getData(), true); 

        Vector VK_compact(compact_dim, false); Vector VC_compact(compact_dim, false);
        mesh.matrix_to_compact_vector(K_k, VK_compact); mesh.matrix_to_compact_vector(C_k, VC_compact);
        svd_gen_K.takeSample(VK_compact.getData(), true); svd_gen_C.takeSample(VC_compact.getData(), true);
        T_prev = T_k; cout << "FOM Step " << step << " converged in " << iter << " iterations.\r" << flush;
    }
    svd_gen_K.endSamples(); svd_gen_C.endSamples(); svd_gen_T.endSamples(); svd_gen_U.endSamples();

    cout << "\n\n=== 2. Offline DEIM & POD Phase (Building Hyper ROM) ===" << endl;
    
    // =========================================================
    // 🌟🌟🌟 核心控制参数：全局截断模态数 (POD & DEIM 共用)
    const int num_modes = 10; 
    // =========================================================
    
    int actual_modes_K = std::min(num_modes, svd_gen_K.getSpatialBasis()->numColumns());
    std::vector<int> deim_indices_K(actual_modes_K), rows_per_proc_K(1);       
    Matrix f_basis_sampled_inv_K(actual_modes_K, actual_modes_K, false); 
    CAROM::DEIM(*(svd_gen_K.getSpatialBasis()), actual_modes_K, deim_indices_K, rows_per_proc_K, f_basis_sampled_inv_K, 0, 1);

    int actual_modes_C = std::min(num_modes, svd_gen_C.getSpatialBasis()->numColumns());
    std::vector<int> deim_indices_C(actual_modes_C), rows_per_proc_C(1);       
    Matrix f_basis_sampled_inv_C(actual_modes_C, actual_modes_C, false); 
    CAROM::DEIM(*(svd_gen_C.getSpatialBasis()), actual_modes_C, deim_indices_C, rows_per_proc_C, f_basis_sampled_inv_C, 0, 1);

    Matrix Psi_K(compact_dim, actual_modes_K, false);
    for(int i=0; i<compact_dim; ++i) for(int j=0; j<actual_modes_K; ++j) Psi_K.item(i,j) = svd_gen_K.getSpatialBasis()->item(i,j);
    Matrix Psi_C(compact_dim, actual_modes_C, false);
    for(int i=0; i<compact_dim; ++i) for(int j=0; j<actual_modes_C; ++j) Psi_C.item(i,j) = svd_gen_C.getSpatialBasis()->item(i,j);

    int actual_modes_T = std::min(num_modes, svd_gen_T.getSpatialBasis()->numColumns());
    Matrix Phi_T(mesh.n_nodes, actual_modes_T, false);
    for(int i=0; i<mesh.n_nodes; ++i) for(int j=0; j<actual_modes_T; ++j) Phi_T.item(i,j) = svd_gen_T.getSpatialBasis()->item(i,j);

    int actual_modes_U = std::min(num_modes, svd_gen_U.getSpatialBasis()->numColumns());
    Matrix Phi_U(mesh.n_dofs_u, actual_modes_U, false);
    for(int i=0; i<mesh.n_dofs_u; ++i) for(int j=0; j<actual_modes_U; ++j) Phi_U.item(i,j) = svd_gen_U.getSpatialBasis()->item(i,j);

    mesh.precompute_deim_elements(deim_indices_K, deim_indices_C);

    cout << "\n=== 3. Online Hyper ROM Phase (Fast Evaluation) ===" << endl;
    for (int i = 0; i < mesh.n_nodes; ++i) T_prev.item(i) = 20.0;

    for (int step = 1; step <= steps; ++step) {
        double current_time = step * dt;
        double T_top_target = 20.0 + (600.0 - 20.0) / 1000.0 * current_time;

        Vector T_k = T_prev; int iter = 0;
        Vector VK_sub(actual_modes_K, false); Vector VC_sub(actual_modes_C, false);

        while (iter < 10) {
            auto start_rom_asm = std::chrono::high_resolution_clock::now();
            mesh.assemble_matrices_local_deim(T_k, deim_indices_K, deim_indices_C, VK_sub, VC_sub);
            
            Vector c_K(actual_modes_K, false), VK_reconstructed(compact_dim, false);
            f_basis_sampled_inv_K.mult(VK_sub, c_K); Psi_K.mult(c_K, VK_reconstructed);
            Vector c_C(actual_modes_C, false), VC_reconstructed(compact_dim, false);
            f_basis_sampled_inv_C.mult(VC_sub, c_C); Psi_C.mult(c_C, VC_reconstructed);
            
            Vector R(mesh.n_nodes, false); for(int i=0; i<mesh.n_nodes; ++i) R.item(i) = 0.0;
            Matrix temp_J(mesh.n_nodes, actual_modes_T, false);
            for(int i=0; i<mesh.n_nodes; ++i) for(int n=0; n<actual_modes_T; ++n) temp_J.item(i, n) = 0.0;

            for(size_t k = 0; k < mesh.L_indices.size(); ++k) {
                int r = mesh.L_indices[k].row; int c = mesh.L_indices[k].col;
                double vc = VC_reconstructed.item(k); double vk = VK_reconstructed.item(k);
                double vj = vc / dt + vk;

                R.item(r) += (vc / dt) * (T_prev.item(c) - T_k.item(c)) - vk * T_k.item(c);
                if (r != c) R.item(c) += (vc / dt) * (T_prev.item(r) - T_k.item(r)) - vk * T_k.item(r);

                for(int n=0; n<actual_modes_T; ++n) {
                    temp_J.item(r, n) += vj * Phi_T.item(c, n);
                    if (r != c) temp_J.item(c, n) += vj * Phi_T.item(r, n);
                }
            }

            // 【核心逻辑】：在未受罚函数污染前，提取出纯净的物理不平衡力
            double residual_norm = 0.0;
	   for(int i=0; i<mesh.n_nodes; ++i) {
	   	 if (!mesh.nodes[i].is_top && !mesh.nodes[i].is_bottom) {
        		residual_norm += R.item(i) * R.item(i);
    		 }
	   }
            residual_norm = sqrt(residual_norm);

            // 【核心逻辑】：加上罚函数权重以指引投影空间完美贴合边界
            for(int i=0; i<mesh.n_nodes; ++i) {
                if (mesh.nodes[i].is_top) { 
                    R.item(i) += penalty * (T_top_target - T_k.item(i)); 
                    for(int n=0; n<actual_modes_T; ++n) temp_J.item(i, n) += penalty * Phi_T.item(i, n); 
                } else if (mesh.nodes[i].is_bottom) { 
                    R.item(i) += penalty * (20.0 - T_k.item(i)); 
                    for(int n=0; n<actual_modes_T; ++n) temp_J.item(i, n) += penalty * Phi_T.item(i, n); 
                }
            }
            auto end_rom_asm = std::chrono::high_resolution_clock::now();
            time_rom_assembly += std::chrono::duration<double>(end_rom_asm - start_rom_asm).count();

            auto start_rom_solve = std::chrono::high_resolution_clock::now();
            Matrix J_red(actual_modes_T, actual_modes_T, false);
            Vector R_red(actual_modes_T, false);
            
            for(int m=0; m<actual_modes_T; ++m) {
                for(int n=0; n<actual_modes_T; ++n) {
                    double val = 0; for(int i=0; i<mesh.n_nodes; ++i) val += Phi_T.item(i, m) * temp_J.item(i, n);
                    J_red.item(m, n) = val;
                }
                double val_R = 0; for(int i=0; i<mesh.n_nodes; ++i) val_R += Phi_T.item(i, m) * R.item(i);
                R_red.item(m) = val_R;
            }

            Vector dc(actual_modes_T, false);
            solve_lapack(J_red, R_red, dc); 
            
            double norm_dc = 0.0;
            Vector dT(mesh.n_nodes, false);
            for(int i=0; i<mesh.n_nodes; ++i) {
                double val = 0; for(int r=0; r<actual_modes_T; ++r) val += Phi_T.item(i, r) * dc.item(r);
                dT.item(i) = val;
            }
            for(int r=0; r<actual_modes_T; ++r) norm_dc += dc.item(r) * dc.item(r);
            norm_dc = sqrt(norm_dc);

            auto end_rom_solve = std::chrono::high_resolution_clock::now();
            time_rom_solve += std::chrono::duration<double>(end_rom_solve - start_rom_solve).count();
            
            for (int i = 0; i < mesh.n_nodes; ++i) T_k.item(i) += gamma * dT.item(i);
            iter++;
            
            // 数学增量 必须达标
            if (norm_dc < epsilon) break; 
        }
        for (int i = 0; i < mesh.n_nodes; ++i) T_rom_history.item(i, step - 1) = T_k.item(i);

        auto start_mech_rom_asm = std::chrono::high_resolution_clock::now();
        Matrix K_U_red(actual_modes_U, actual_modes_U, false); Vector F_th_red(actual_modes_U, false);
        mesh.assemble_mechanical_reduced(T_k, Phi_U, K_U_red, F_th_red); 
        auto end_mech_rom_asm = std::chrono::high_resolution_clock::now();
        time_rom_assembly += std::chrono::duration<double>(end_mech_rom_asm - start_mech_rom_asm).count();

        auto start_mech_rom_solve = std::chrono::high_resolution_clock::now();
        Vector dc_U(actual_modes_U, false); solve_lapack(K_U_red, F_th_red, dc_U);
        Vector U_rom(mesh.n_dofs_u, false);
        for(int i=0; i<mesh.n_dofs_u; ++i) {
            double val = 0; for(int r=0; r<actual_modes_U; ++r) val += Phi_U.item(i, r) * dc_U.item(r);
            U_rom.item(i) = val;
        }
        auto end_mech_rom_solve = std::chrono::high_resolution_clock::now();
        time_rom_solve += std::chrono::duration<double>(end_mech_rom_solve - start_mech_rom_solve).count();

        for (int i = 0; i < mesh.n_dofs_u; ++i) U_rom_history.item(i, step - 1) = U_rom.item(i);
        T_prev = T_k; cout << "ROM Step " << step << " converged in " << iter << " iterations.\r" << flush;
    }

    export_coupled_results(T_fom_history, U_fom_history, T_rom_history, U_rom_history, mesh, steps, dt);

    // ==========================================
    // 输出统计报告
    // ==========================================
    cout << "\n=== Computational Efficiency Report (Seconds) ===" << endl;
    cout << std::left << std::setw(30) << "Category" 
         << std::setw(20) << "FOM" 
         << std::setw(20) << "Hyper ROM" << endl;
    cout << std::string(65, '-') << endl;
    
    cout << std::left << std::setw(30) << "Matrix Assembly Time:" 
         << std::fixed << std::setprecision(5) << std::setw(20) << time_fom_assembly 
         << std::setw(20) << time_rom_assembly << endl;

    cout << std::left << std::setw(30) << "Equation Solving Time:" 
         << std::fixed << std::setprecision(5) << std::setw(20) << time_fom_solve 
         << std::setw(20) << time_rom_solve << endl;

    cout << std::string(65, '-') << endl;
    cout << std::left << std::setw(30) << "Total CPU Runtime:" 
         << std::fixed << std::setprecision(5) << std::setw(20) << (time_fom_assembly + time_fom_solve) 
         << std::setw(20) << (time_rom_assembly + time_rom_solve) << endl;

    return 0;
}
