#include <iostream>
#include <vector>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <Eigen/Dense>
#include <functional>
using namespace std;

// ==========================================
// CONFIGURATION
// ==========================================
struct Config {
    const int Z = 13;               // Aluminum
    const double Z_val = 3.0;       // Valence charge
    const int grid_points = 2000;
    const double r_min = 1e-5;
    const double r_max = 80.0;
    const double mix_alpha = 0.4;   // SCF Mixing
    const double scf_tol = 1e-7;
    const int max_scf_iter = 100;

    // Cutoff radii for s and p channels (a.u.)
    const double rc_s = 2.0;
    const double rc_p = 2.20;
    
    // Electronic configuration: n, l, occupancy
    struct State { int n; int l; double occ; };
    const std::vector<State> config = {
        {1, 0, 2.0}, // 1s
        {2, 0, 2.0}, // 2s
        {2, 1, 6.0}, // 2p
        {3, 0, 2.0}, // 3s (Valence)
        {3, 1, 1.0}  // 3p (Valence)
    };
} conf;

// ==========================================
// UTILS & PHYSICS CONSTANTS
// ==========================================
const double PI = 3.14159265358979323846;

struct Grid {
    int N;
    double a, b; // x = a*i + b
    Eigen::VectorXd r;
    Eigen::VectorXd r_sq;
    Eigen::VectorXd dr;     // dr/dx = r
    Eigen::VectorXd dr_sq;  // (dr/dx)^2 = r^2
    double dx;

    void init(int n_points, double rmin, double rmax) {
        N = n_points;
        dx = std::log(rmax / rmin) / (N - 1);
        r.resize(N);
        r_sq.resize(N);
        
        for (int i = 0; i < N; ++i) {
            double x = std::log(rmin) + i * dx;
            r[i] = std::exp(x);
            r_sq[i] = r[i] * r[i];
        }
    }
};

// ==========================================
// POTENTIALS (LDA PZ81)
// ==========================================
void calc_correlation(double rs, double& ec, double& vc) {
    if (rs < 1.0) {
        ec = -0.0480 + 0.0311 * std::log(rs) - 0.0116 * rs + 0.0020 * rs * std::log(rs);
        vc = -0.0480 + 0.0311 * std::log(rs) - 0.0116 * rs + 0.0020 * rs * std::log(rs)
             - (rs / 3.0) * (0.0311 / rs - 0.0116 + 0.0020 * (1.0 + std::log(rs)));
    } else {
        double gamma = -0.1423;
        double beta1 = 1.0529;
        double beta2 = 0.3334;
        double sqrtrs = std::sqrt(rs);
        double den = 1.0 + beta1 * sqrtrs + beta2 * rs;
        ec = gamma / den;
        vc = ec * (1.0 + (7.0 / 6.0) * beta1 * sqrtrs + (4.0 / 3.0) * beta2 * rs) / den;
    }
}

Eigen::VectorXd get_Vxc(const Eigen::VectorXd& rho, const Grid& grid) {
    Eigen::VectorXd Vxc(grid.N);
    for (int i = 0; i < grid.N; ++i) {
        double rho_val = rho[i] / (4.0 * PI * grid.r_sq[i]); // Convert radial dens to vol dens
        if (rho_val < 1e-15) {
            Vxc[i] = 0.0;
            continue;
        }
        double rs = std::pow(3.0 / (4.0 * PI * rho_val), 1.0 / 3.0);
        
        // Exchange
        double vx = -(3.0 / PI) * std::pow(3.0 * PI * PI * rho_val, 1.0 / 3.0);
        
        // Correlation (PZ81)
        double ec, vc;
        calc_correlation(rs, ec, vc);
        
        Vxc[i] = vx + vc;
    }
    return Vxc;
}

Eigen::VectorXd get_Hartree(const Eigen::VectorXd& rho, const Grid& grid) {
    // Solve Poisson via Integration: U(r) = (1/r) * integral_0^r x^2 n(x) dx + integral_r^inf x n(x) dx
    // With Simpson's rule or Trapezoidal on log grid
    Eigen::VectorXd Vh(grid.N);
    Eigen::VectorXd integral1(grid.N);
    Eigen::VectorXd integral2(grid.N);
    
    // rho input is strictly radial density sum |u|^2 * occ. No 4pi r^2 factor needed for integral
    // Vol density n(r) = rho(r) / (4pi r^2)
    // Poisson: V(r) = 4pi [ (1/r) int_0^r y^2 n(y) dy + int_r^inf y n(y) dy ]
    //               = 4pi [ (1/r) int_0^r (rho(y)/4pi) dy + int_r^inf (rho(y)/4pi y) dy ]
    //               = (1/r) int_0^r rho(y) dy + int_r^inf (rho(y)/y) dy
    
    double sum1 = 0.0;
    for(int i=0; i<grid.N; ++i) {
        double dr = grid.r[i] * grid.dx; 
        sum1 += rho[i] * dr; // Simple rect integration is okay for fine log mesh
        integral1[i] = sum1;
    }

    double sum2 = 0.0;
    for(int i=grid.N-1; i>=0; --i) {
        double dr = grid.r[i] * grid.dx;
        sum2 += (rho[i] / grid.r[i]) * dr;
        integral2[i] = sum2;
    }

    for(int i=0; i<grid.N; ++i) {
        Vh[i] = integral1[i] / grid.r[i] + integral2[i];
    }
    return Vh;
}

// ==========================================
// RADIAL SOLVER (Numerov)
// ==========================================
// Returns nodes count. Updates wavefunc u.
int solve_radial(int l, double E, const Eigen::VectorXd& V, const Grid& grid, Eigen::VectorXd& u) {
    int N = grid.N;
    double dx = grid.dx;
    double dx2 = dx * dx;
    
    Eigen::VectorXd g(N);
    for (int i = 0; i < N; ++i) {
        // Transformed eqn for x=ln(r): d^2u/dx^2 + [2r^2(E-V) - (l+0.5)^2] u = 0
        g[i] = 2.0 * grid.r_sq[i] * (E - V[i]) - std::pow(l + 0.5, 2);
    }

    // Classic turning point for matching
    int match_idx = N - 50;
    for (int i = N - 2; i > 10; --i) {
        if (g[i] < 0 && g[i-1] > 0) { // Approximate location where Veff ~ E
            match_idx = i;
            break;
        }
    }
    if (match_idx > N - 100) match_idx = N - 100;
    if (match_idx < 100) match_idx = 100;

    // Outward
    Eigen::VectorXd u_out = Eigen::VectorXd::Zero(N);
    u_out[0] = std::pow(grid.r[0], l + 1); // asymptotic
    u_out[1] = std::pow(grid.r[1], l + 1);
    
    for (int i = 1; i < match_idx; ++i) {
        double c0 = 1.0 + g[i-1] * dx2 / 12.0;
        double c1 = 2.0 - g[i]   * 10.0 * dx2 / 12.0;
        double c2 = 1.0 + g[i+1] * dx2 / 12.0;
        u_out[i+1] = (c1 * u_out[i] - c0 * u_out[i-1]) / c2;
        if(std::abs(u_out[i+1]) > 1e10) { // Rescale to prevent overflow
             u_out.segment(0, i+2) *= 1e-10;
        }
    }

    // Inward
    Eigen::VectorXd u_in = Eigen::VectorXd::Zero(N);
    u_in[N-1] = 0.0;
    u_in[N-2] = 1e-10; // Small start
    
    for (int i = N - 2; i > match_idx; --i) {
        double c0 = 1.0 + g[i+1] * dx2 / 12.0;
        double c1 = 2.0 - g[i]   * 10.0 * dx2 / 12.0;
        double c2 = 1.0 + g[i-1] * dx2 / 12.0;
        u_in[i-1] = (c1 * u_in[i] - c0 * u_in[i+1]) / c2;
         if(std::abs(u_in[i-1]) > 1e10) { 
             u_in.segment(i-1, N-(i-1)) *= 1e-10;
        }
    }

    // Match
    double ratio = u_out[match_idx] / u_in[match_idx];
    u = u_out;
    for (int i = match_idx + 1; i < N; ++i) {
        u[i] = u_in[i] * ratio;
    }

    // Normalize roughly to count nodes
    double norm = 0.0;
    for(int i=0; i<N; ++i) norm += u[i]*u[i]*grid.r[i]*dx;
    u /= std::sqrt(norm);

    // Count nodes
    int nodes = 0;
    for (int i = 1; i < N; ++i) {
        if (u[i] * u[i-1] < 0) nodes++;
    }
    return nodes;
}

double find_eigenvalue(int n, int l, const Eigen::VectorXd& V, const Grid& grid) {
    double E_min = -conf.Z * conf.Z; 
    double E_max = -1e-5;
    double E = E_min;
    
    int target_nodes = n - l - 1;
    Eigen::VectorXd u(grid.N);

    // Bisection
    for (int iter = 0; iter < 100; ++iter) {
        E = 0.5 * (E_min + E_max);
        int nodes = solve_radial(l, E, V, grid, u);
        
        if (nodes > target_nodes) {
            E_max = E; // Too energetic, wavefunction oscillates too much
        } else if (nodes < target_nodes) {
            E_min = E; // Not energetic enough
        } else {
            if ((E_max - E_min) < 1e-9) break;
            double E_try = E;
        }
        
        // Re-eval derivative jump direction if nodes are correct
        if (nodes == target_nodes) {
             E_min = E; 
        }
    }
    return E;
}

// Better Solver that minimizes flux jump
double solve_eigenstate(int n, int l, const Eigen::VectorXd& V, const Grid& grid, Eigen::VectorXd& u_final) {
    double E_lower = -conf.Z * conf.Z; 
    double E_upper = -1e-8;
    double E = (E_lower + E_upper) / 2.0;

    for(int iter=0; iter<100; ++iter) {
        // We need u_out and u_in separate
        int N = grid.N;
        double dx = grid.dx;
        double dx2 = dx*dx;
        Eigen::VectorXd g(N);
        for(int i=0; i<N; ++i) g[i] = 2.0*grid.r_sq[i]*(E - V[i]) - std::pow(l+0.5, 2);
        
        int match = 0;
        for(int i=N-2; i>10; --i) { if(g[i]<0 && g[i-1]>0) { match=i; break; } }
        if(match==0) match = N/2;

        Eigen::VectorXd u_out = Eigen::VectorXd::Zero(N);
        u_out[0] = std::pow(grid.r[0], l+1); u_out[1] = std::pow(grid.r[1], l+1);
        for(int i=1; i<match; ++i) {
             double c0 = 1.0 + g[i-1]*dx2/12.0;
             double c1 = 2.0 - g[i]*10.0*dx2/12.0;
             double c2 = 1.0 + g[i+1]*dx2/12.0;
             u_out[i+1] = (c1*u_out[i] - c0*u_out[i-1])/c2;
             if(std::abs(u_out[i+1])>1e10) u_out.segment(0, i+2) *= 1e-10;
        }

        Eigen::VectorXd u_in = Eigen::VectorXd::Zero(N);
        u_in[N-1] = 1e-20; u_in[N-2] = 1e-10;
        for(int i=N-2; i>match; --i) {
             double c0 = 1.0 + g[i+1]*dx2/12.0;
             double c1 = 2.0 - g[i]*10.0*dx2/12.0;
             double c2 = 1.0 + g[i-1]*dx2/12.0;
             u_in[i-1] = (c1*u_in[i] - c0*u_in[i+1])/c2;
             if(std::abs(u_in[i-1])>1e10) u_in.segment(i-1, N-(i-1)) *= 1e-10;
        }

        // Scale
        double scale = u_out[match] / u_in[match];
        for(int i=match; i<N; ++i) u_in[i] *= scale;

        // Count nodes
        int nodes = 0;
        for(int i=1; i<match; ++i) if(u_out[i]*u_out[i-1]<0) nodes++;
        for(int i=match+1; i<N; ++i) if(u_in[i]*u_in[i-1]<0) nodes++;
        
        // Log derivative jump
        double d_out = (u_out[match] - u_out[match-1]) / dx;
        double d_in  = (u_in[match+1] - u_in[match]) / dx;
                
        double diff = (d_out - d_in) / u_out[match]; // Normalized jump

        int target = n - l - 1;
        if (nodes != target) {
            if (nodes > target) E_upper = E;
            else E_lower = E;
        } else {
            if (diff > 0) E_lower = E;
            else E_upper = E;
        }
        
        if (std::abs(E_upper - E_lower) < 1e-11) {
            // Stich
            u_final = u_out;
            for(int i=match+1; i<N; ++i) u_final[i] = u_in[i];
            
            // Normalize
            double norm = 0;
            for(int i=0; i<N; ++i) norm += u_final[i]*u_final[i]*grid.r[i]*dx;
            u_final /= std::sqrt(norm);
            return E;
        }
        E = 0.5 * (E_upper + E_lower);
    }
    return E;
}


// ==========================================
// PSEUDO WAVEFUNCTION GENERATOR
// ==========================================
// Polynomial form: P(r) = c0 + c2*r^2 + c4*r^4 + c6*r^6
// u_ps = r^(l+1) * exp(P(r))
struct PseudoRes {
    Eigen::VectorXd u;
    Eigen::VectorXd Vscr; // Screened potential
    double rc;
};

PseudoRes generate_pseudopotential(int l, double rc, double E_ae, const Eigen::VectorXd& u_ae, const Eigen::VectorXd& V_ae_total, const Grid& grid) {
    PseudoRes res;
    res.rc = rc;
    res.u = u_ae; // Default outside
    
    // 1. Find index of rc
    int idx_rc = 0;
    while(grid.r[idx_rc] < rc && idx_rc < grid.N-1) idx_rc++;
    
    double r_val = grid.r[idx_rc];
    
    // 2. Get derivatives of AE wavefunction at rc
    // Using 5-point stencil on radial grid? 
    // Data is on log grid. u(x).
    // du/dr = (1/r) du/dx
    // d2u/dr2 = (1/r^2) (d2u/dx2 - du/dx)
    
    auto get_derivs = [&](int i) {
        double dx = grid.dx;
        // Central difference for derivatives w.r.t x
        double u0 = u_ae[i];
        double u_p1 = u_ae[i+1]; double u_p2 = u_ae[i+2];
        double u_m1 = u_ae[i-1]; double u_m2 = u_ae[i-2];
        
        double du_dx = (-u_p2 + 8*u_p1 - 8*u_m1 + u_m2) / (12*dx);
        double d2u_dx2 = (-u_p2 + 16*u_p1 - 30*u0 + 16*u_m1 - u_m2) / (12*dx*dx);
        
        double r = grid.r[i];
        double du_dr = du_dx / r;
        double d2u_dr2 = (d2u_dx2 - du_dx) / (r*r);
        return std::make_pair(du_dr, d2u_dr2);
    };
    
    auto derivs = get_derivs(idx_rc);
    double val_ae = u_ae[idx_rc];
    double sign_at_rc = (val_ae > 0) ? 1 : -1;
    double slp_ae = derivs.first;
    double curv_ae = derivs.second;
    
    // Calculate P, P', P'' at rc
    // u = r^(l+1) e^P
    // ln u = (l+1) ln r + P
    // P = ln u - (l+1) ln r
    // P' = u'/u - (l+1)/r
    // P'' = (u''u - u'^2)/u^2 + (l+1)/r^2
    
    double P_rc = std::log(abs(val_ae)) - (l+1)*std::log(abs(r_val));
    // cout<<val_ae<<" "<<r_val<<endl;
    double Pp_rc = slp_ae/val_ae - (l+1)/r_val;
    double Ppp_rc = (curv_ae*val_ae - slp_ae*slp_ae)/(val_ae*val_ae) + (l+1)/(r_val*r_val);
    
    // Target Norm
    double norm_ae = 0.0;
    for(int i=0; i<=idx_rc; ++i) {
        norm_ae += u_ae[i]*u_ae[i]*grid.r[i]*grid.dx;
    }
    
    // Solve for coefficients: c0, c2, c4, c6
    // Equations:
    // 1) c0 + c2 r^2 + c4 r^4 + c6 r^6 = P
    // 2) 2 c2 r + 4 c4 r^3 + 6 c6 r^5 = P'
    // 3) 2 c2 + 12 c4 r^2 + 30 c6 r^4 = P''
    // 4) Norm match
    
    // We iterate on c6 to match norm.
    // Express c0, c2, c4 in terms of c6 and BCs
    
    double r2 = r_val*r_val;
    double r4 = r2*r2;
    
    // System for c2, c4 given c6:
    // 2r c2 + 4r^3 c4 = P' - 6 c6 r^5
    // 2  c2 + 12r^2 c4 = P'' - 30 c6 r^4
    
    // Matrix M = [2r, 4r^3; 2, 12r^2]
    // Det = 24r^3 - 8r^3 = 16r^3
    
    auto solve_coeffs = [&](double c6) -> Eigen::Vector3d {
        double r = r_val;
        double r2 = r * r;
        double r3 = r2 * r;
        double r4 = r2 * r2;
        double r5 = r3 * r2;
        double r6 = r3 * r3;

        double rhs1 = Pp_rc - 6.0 * c6 * r5;
        double rhs2 = Ppp_rc - 30.0 * c6 * r4;
        
        double c4 = (r * rhs2 - rhs1) / (8.0 * r3);
        double c2 = (3.0 * rhs1 - r * rhs2) / (4.0 * r);

        double c0 = P_rc - c2 * r2 - c4 * r4 - c6 * r6;
        return Eigen::Vector3d(c0, c2, c4);

    };

    
    double c6_min = -10.0;
    double c6_max = 10.0;
    double c6 = 0.0;
    
    for(int iter=0; iter<50; ++iter) {
        c6 = (c6_min + c6_max) * 0.5;
        Eigen::Vector3d coeffs = solve_coeffs(c6);
        
        // Construct temporary u_ps
        double norm_ps = 0.0;
        for(int i=0; i<=idx_rc; ++i) {
            double r = grid.r[i];
            double P = coeffs[0] + coeffs[1]*r*r + coeffs[2]*std::pow(r,4) + c6*std::pow(r,6);
            double val = std::pow(r, l+1) * std::exp(P);
            norm_ps += val*val * r * grid.dx;
        }
        cout<<c6<<" "<<norm_ps<<" "<<norm_ae<<endl;
        if (norm_ps > norm_ae) c6_min = c6;
        else c6_max = c6;
        
        if (std::abs(norm_ps - norm_ae) < 1e-10) break;
    }
    
    // Finalize
    Eigen::Vector3d coeffs = solve_coeffs(c6);
    double c0 = coeffs[0]; double c2 = coeffs[1]; double c4 = coeffs[2];
    
    res.Vscr.resize(grid.N);
    
    for(int i=0; i<grid.N; ++i) {
        double r = grid.r[i];
        if (i <= idx_rc) {
            double P = c0 + c2*r*r + c4*std::pow(r,4) + c6*std::pow(r,6);
            res.u[i] = sign_at_rc * std::pow(r, l+1) * std::exp(P);
            
            // Invert to get Potential
            double Pp = 2*c2*r + 4*c4*std::pow(r,3) + 6*c6*std::pow(r,5);
            double Ppp = 2*c2 + 12*c4*r*r + 30*c6*std::pow(r,4);
            
            double term = (l+1)/r + Pp;
            double u_pp_u = -(l+1)/(r*r) + Ppp + term*term;
            
            res.Vscr[i] = E_ae - (l*(l+1))/(2*r*r) + 0.5 * u_pp_u;
        } else {
            res.Vscr[i] = V_ae_total[i]; 
        }
    }
    std::cout<<"Hey"<<" "<<c0<<" "<<c2<<" "<<c4<<" "<<c6<<endl;
    return res;
}

// ==========================================
// MAIN
// ==========================================
int main() {
    Grid grid;
    grid.init(conf.grid_points, conf.r_min, conf.r_max);

    // Initial Guess: Thomas-Fermi like or just screened Coulomb
    Eigen::VectorXd rho = Eigen::VectorXd::Zero(grid.N);
    
    // Simple start density: sum of exp
    for(int i=0; i<grid.N; ++i) {
        double r = grid.r[i];
        double d = std::exp(-2.0*r); // dummy
        rho[i] = conf.Z * d * 4 * PI * r * r; // Very crude
    }
    // Normalize rho to Z
    double sum = 0; 
    for(int i=0; i<grid.N; ++i) sum += rho[i] * grid.r[i] * grid.dx; // integrated 4pi r^2 rho_vol
    
    // Reset rho to proper radial density guess
    for(int i=0; i<grid.N; ++i) {
        double r = grid.r[i];
        rho[i] = conf.Z * r * r * std::exp(-r); // Gamma dist
    }
    sum = 0; for(int i=0; i<grid.N; ++i) sum += rho[i] * grid.dx;
    rho *= conf.Z / sum;

    Eigen::VectorXd V_eff(grid.N);
    std::vector<Eigen::VectorXd> orbitals(conf.config.size());
    std::vector<double> eigenvalues(conf.config.size());

    std::cout << "Starting AE SCF Calculation for Al (Z=13)..." << std::endl;

    // SCF LOOP
    for (int iter = 0; iter < conf.max_scf_iter; ++iter) {
        

        // 1. Build Potential
        Eigen::VectorXd Vh = get_Hartree(rho, grid);
        Eigen::VectorXd Vxc = get_Vxc(rho, grid);
        
        for (int i = 0; i < grid.N; ++i) {
            V_eff[i] = -conf.Z / grid.r[i] + Vh[i] + Vxc[i];
        }

        // 2. Solve Schrodinger for each state
        Eigen::VectorXd rho_new = Eigen::VectorXd::Zero(grid.N);
        
        for (size_t k = 0; k < conf.config.size(); ++k) {
            int n = conf.config[k].n;
            int l = conf.config[k].l;
            double occ = conf.config[k].occ;
            
            eigenvalues[k] = solve_eigenstate(n, l, V_eff, grid, orbitals[k]);
            
            // Accumulate density
            for (int i = 0; i < grid.N; ++i) {
                rho_new[i] += occ * orbitals[k][i] * orbitals[k][i];
            }
        }

        // 3. Mixing
        double diff = 0.0;
        for(int i=0; i<grid.N; ++i) diff += std::abs(rho_new[i] - rho[i]) * grid.r[i] * grid.dx;
        
        std::cout << "Iter " << std::setw(3) << iter << " | dRho: " << std::scientific << diff << " | E_3p: " << eigenvalues.back() << std::endl;

        if (diff < conf.scf_tol) break;

        rho = (1.0 - conf.mix_alpha) * rho + conf.mix_alpha * rho_new;
    }
    std::cout << "AE SCF Converged." << std::endl;

    // ==========================================
    // PSEUDIZATION
    // ==========================================
    std::cout << "Generating Pseudopotentials..." << std::endl;
    
    // Indices for 3s and 3p
    int idx_3s = 3; 
    int idx_3p = 4;
    
    Eigen::VectorXd Vh_ae = get_Hartree(rho, grid);
    Eigen::VectorXd Vxc_ae = get_Vxc(rho, grid);
    Eigen::VectorXd V_ae_total(grid.N);
    for(int i=0; i<grid.N; ++i) V_ae_total[i] = -conf.Z/grid.r[i] + Vh_ae[i] + Vxc_ae[i];

    PseudoRes ps_s = generate_pseudopotential(0, conf.rc_s, eigenvalues[idx_3s], orbitals[idx_3s], V_ae_total, grid);
    PseudoRes ps_p = generate_pseudopotential(1, conf.rc_p, eigenvalues[idx_3p], orbitals[idx_3p], V_ae_total, grid);
    // std::cout<<V_ae_total;
    Eigen::VectorXd rho_ps = Eigen::VectorXd::Zero(grid.N);
    // Valence only: 3s (2.0), 3p (1.0)
    for(int i=0; i<grid.N; ++i) {
        rho_ps[i] = 2.0 * ps_s.u[i]*ps_s.u[i] + 1.0 * ps_p.u[i]*ps_p.u[i];
    }
    // std::cout<<ps_s.u[0]<<std::endl;
    Eigen::VectorXd Vh_ps = get_Hartree(rho_ps, grid);
    Eigen::VectorXd Vxc_ps = get_Vxc(rho_ps, grid);

    Eigen::VectorXd V_ion_s(grid.N), V_ion_p(grid.N);
    for(int i=0; i<grid.N; ++i) {
        V_ion_s[i] = ps_s.Vscr[i] - Vh_ps[i] - Vxc_ps[i];
        V_ion_p[i] = ps_p.Vscr[i] - Vh_ps[i] - Vxc_ps[i];
    }
    // for(int i=0; i<grid.N; ++i)
    // std::cout<<ps_s.Vscr[i]<<std::endl;

    // ==========================================
    // OUTPUT
    // ==========================================
    std::ofstream file("../../../../Al_LDA.ps");
    file << std::scientific << std::setprecision(8);
    file << "# r  V_ion_s  V_ion_p  u_3s_ae  u_3s_ps  u_3p_ae  u_3p_ps" << std::endl;
    
    for(int i=0; i<grid.N; ++i) {
        if (grid.r[i] > 10.0) break; // Limit output range
        file << grid.r[i] << " " 
             << V_ion_s[i] << " " << V_ion_p[i] << " "
             << orbitals[idx_3s][i] << " " << ps_s.u[i] << " "
             << orbitals[idx_3p][i] << " " << ps_p.u[i] << std::endl;
    }
    file.close();

    std::cout << "Done. Results written to Al_LDA.ps" << std::endl;
    
    return 0;
}