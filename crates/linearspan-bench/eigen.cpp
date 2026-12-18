// Standalone process for tools/benchmark_ecosystem.py. No Rust linkage.
#include <Eigen/Dense>
#include <Eigen/SparseCholesky>
#include <Eigen/CholmodSupport>
#include <bit>
#include <chrono>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <type_traits>

using Eigen::MatrixXd;
using Eigen::VectorXd;
using Sparse = Eigen::SparseMatrix<double>;
using Cholmod = Eigen::CholmodDecomposition<Sparse>;
static_assert(std::endian::native == std::endian::little);
static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559);

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void read_values(auto& values) {
    if (!values.size()) return;
    std::cin.read(reinterpret_cast<char*>(values.data()), 8 * values.size());
    require(std::cin && values.allFinite(), "invalid or truncated input");
}

Sparse grid(int side, double shift) {
    require(shift == .05, "unexpected grid shift");
    int size = side * side;
    Sparse a(size, size);
    a.reserve(5 * size);
    for (int j = 0; j < size; ++j) {
        a.startVec(j);
        bool left = j % side != 0, right = j % side != side - 1;
        bool up = j >= side, down = j + side < size;
        if (up) a.insertBack(j - side, j) = -1;
        if (left) a.insertBack(j - 1, j) = -1;
        a.insertBack(j, j) = shift + (left + right + up + down);
        if (right) a.insertBack(j + 1, j) = -1;
        if (down) a.insertBack(j + side, j) = -1;
    }
    a.finalize();
    return a;
}

// Force materialization of every output in each iteration. Packet checks and
// serialization only run on the untimed validation request.
void output(bool capture, const auto&... parts) {
    auto observe = [](const auto& part) {
        asm volatile("" : : "r"(part.data()) : "memory");
    };
    (observe(parts), ...);
    if (!capture) return;
    require((parts.allFinite() && ...), "nonfinite result");
    std::cout << (parts.size() + ...) << '\n';
    (std::cout.write(reinterpret_cast<const char*>(parts.data()), 8 * parts.size()), ...);
}

template<class Solver>
void direct(const Sparse& a, const VectorXd& b, bool capture) {
    Solver solver;
    if constexpr (std::is_same_v<Solver, Cholmod>) {
        auto& common = solver.cholmod();
        common.print = 0;
        common.nthreads_max = 1;
        common.nmethods = 1;
        common.method[0].ordering = CHOLMOD_AMD;
    }
    solver.compute(a);
    require(solver.info() == Eigen::Success, "grid factorization failed");
    VectorXd x = solver.solve(b);
    require(solver.info() == Eigen::Success, "grid solve failed");
    output(capture, x);
}

int main(int argc, char** argv) try {
    require(argc == 2 && std::string_view(argv[1]) == "--ecosystem-worker", "invalid arguments");
    char line[257];
    std::cin.getline(line, sizeof line);
    require(std::cin.good() && std::string_view(line).size() + 1 == size_t(std::cin.gcount()),
            "invalid header");
    std::istringstream header(line);
    std::string engine, op, extra;
    int m, n, threads, inner;
    require((header >> engine >> op >> m >> n >> threads >> inner) && !(header >> extra)
            && threads == 1 && inner > 0 && inner <= 1000000
            && n > 0 && n <= 2048 && m > 0 && m <= 4194304 / n, "invalid parameters");
    bool sparse = op == "griddirect", cholmod = engine == "cholmod";
    require(engine == "eigen" || (cholmod && sparse), "invalid engine");
    require((sparse && m >= 2 && m <= 256 && n == 1) || (op == "lstsq" && m >= n)
            || (op == "svd" && m <= 2048)
            || ((op == "cholesky" || op == "solve" || op == "eigh") && m == n),
            "invalid operation or shape");

    MatrixXd a(sparse ? 1 : m, n);
    VectorXd b(sparse ? m*m : (op == "solve" || op == "lstsq") ? m : 0);
    read_values(a);
    read_values(b);
    Sparse laplacian;
    if (sparse) laplacian = grid(m, a(0, 0));
    if (cholmod) {
        int version[3];
        cholmod_version(version);
        std::cout << "CHOLMOD-" << version[0] << '.' << version[1] << '.' << version[2] << '+';
    }
    std::cout << "Eigen-" << EIGEN_WORLD_VERSION << '.' << EIGEN_MAJOR_VERSION
              << '.' << EIGEN_MINOR_VERSION << std::endl;

    auto run = [&](bool capture) {
        if (cholmod) direct<Cholmod>(laplacian, b, capture);
        else if (sparse) direct<Eigen::SimplicialLLT<Sparse>>(laplacian, b, capture);
        else if (op == "cholesky") {
            Eigen::LLT<MatrixXd> f(a);
            require(f.info() == Eigen::Success, "LLT failed");
            if (capture) output(true, MatrixXd(f.matrixL()));
            else output(false, f.matrixLLT());
        } else if (op == "solve") {
            Eigen::PartialPivLU<MatrixXd> f(a); // No info() for PartialPivLU.
            require((f.matrixLU().diagonal().array() != 0).all(), "singular matrix");
            output(capture, VectorXd(f.solve(b)));
        } else if (op == "lstsq") {
            Eigen::ColPivHouseholderQR<MatrixXd> f(a);
            require(f.info() == Eigen::Success && f.rank() == n, "QR failed or deficient");
            output(capture, VectorXd(f.solve(b)));
        } else if (op == "eigh") {
            Eigen::SelfAdjointEigenSolver<MatrixXd> f(a);
            require(f.info() == Eigen::Success, "eigh failed");
            output(capture, f.eigenvalues(), f.eigenvectors());
        } else {
            Eigen::BDCSVD<MatrixXd> f(a, Eigen::ComputeThinU | Eigen::ComputeThinV);
            require(f.info() == Eigen::Success, "SVD failed");
            output(capture, f.singularValues(), f.matrixU(), f.matrixV());
        }
    };
    using namespace std::chrono;
    for (;;) {
        int cmd = std::cin.get();
        if (cmd == 'q') return 0;
        if (cmd == 'v') run(true);
        else {
            require(cmd == 't', "invalid command");
            auto start = steady_clock::now();
            for (int i = 0; i < inner; ++i) run(false);
            auto elapsed = steady_clock::now() - start;
            std::cout << duration_cast<nanoseconds>(elapsed).count() << '\n';
        }
        std::cout.flush();
        require(std::cout.good(), "output failed");
    }
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
