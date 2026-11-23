// Full-body inverse kinematics by damped least squares with a null-space posture task.
//
// This follows the IK chapter of the capstone report (eqs. 22 to 24, 41 and 42, Tables 2
// and 7) and the original solver, full_body_ik/walkie_ik/inverse_kinematics.py. One step is
//
//   dq = (J'J + Lambda W)^-1 J'e  +  (I - P) K (q_rest - q)
//
// where Lambda holds each joint's damping squared, W raises the damping of a joint that
// moves toward a limit inside the margin, and P = V diag(s^2 / (s^2 + nu^2)) V' is the soft
// projector onto the task space from the SVD of J. The second term moves the posture
// without moving the hand.
//
// The original runs one step per control tick. A planner needs a final joint state, so
// solve() iterates until the posture stops changing and then runs a few steps of the hand
// task alone, which remove what the soft projector lets through. Iterated to convergence,
// damping only sets how fast each joint moves there: where the joints end up is decided by
// the posture terms, so every joint the caller frees should have one.

#pragma once

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <Eigen/Geometry>
#include <Eigen/SVD>

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>
#include <vector>

namespace dls_ik
{

// Report Table 2: the base and the lift move slower than the arm.
constexpr double kBaseDamping = 0.6;
constexpr double kArmDamping = 0.2;
// The original's ARM_REST_GAIN, toward the rest posture, and DESIRED_GAIN, which holds the
// base and the lift near a desired pose. Here that pose is where they stand.
constexpr double kRestGain = 0.05;
constexpr double kHoldGain = 0.05;

struct Joint
{
    double damping{kArmDamping};
    double lower{-std::numeric_limits<double>::infinity()};
    double upper{std::numeric_limits<double>::infinity()};
    bool wraps{false};  // a heading: no limits, kept in [-pi, pi]
    double rest{std::numeric_limits<double>::quiet_NaN()};  // posture target, NaN for none
    double gain{0.0};                                        // posture gain K
    bool active{true};  // false holds the joint at its seed, as the report's eq. 41 does
};

struct Settings
{
    double orientation_weight{0.5};  // scales the orientation rows of J and e
    double limit_margin{0.15};       // fraction of the range where W starts to rise
    double limit_gain{50.0};
    double limit_epsilon{1e-3};
    int limit_refinements{2};  // W depends on the step's direction, so the step is solved again
    double null_damping{0.01};
    double max_step{0.2};  // largest change of one variable in one iteration
    int max_iterations{300};
    int polish_iterations{50};
    double settled_step{1e-4};  // the posture has settled once no variable moves more than this
    double position_tolerance{1e-4};
    double orientation_tolerance{1e-3};
};

// Fills the tip pose and its 6 x n geometric Jacobian, linear rows first, both in the frame
// the target is given in, for the variable values q.
using Kinematics =
    std::function<void(const Eigen::VectorXd & q, Eigen::Isometry3d & tip, Eigen::MatrixXd & jacobian)>;

struct Result
{
    Eigen::VectorXd q;
    bool reached{false};
    int iterations{0};
    int iterations_to_mm{-1};  // steps taken until the hand was within 1 mm, -1 if never
    double position_error{0.0};
    double orientation_error{0.0};
};

inline double wrapAngle(double angle)
{
    return std::remainder(angle, 2.0 * M_PI);
}

// Whether `a` and `b` lie within `tolerance` of each other in every joint, a joint that wraps
// measured the short way round. Vectors of a different size than `joints` are never the same.
inline bool sameSolution(
    const std::vector<Joint> & joints, const Eigen::VectorXd & a, const Eigen::VectorXd & b, double tolerance)
{
    if (static_cast<std::size_t>(a.size()) != joints.size() || b.size() != a.size()) return false;
    for (Eigen::Index i = 0; i < a.size(); ++i) {
        const double d = a[i] - b[i];
        if (!(std::abs(joints[static_cast<std::size_t>(i)].wraps ? wrapAngle(d) : d) <= tolerance)) return false;
    }
    return true;
}

// Report eq. 23: 1 outside the margin, rising steeply as the joint nears the limit it moves
// toward. A joint without two finite limits is never weighted.
inline double limitWeight(const Joint & joint, double q, double dq, const Settings & s)
{
    if (joint.wraps || !std::isfinite(joint.lower) || !std::isfinite(joint.upper)) return 1.0;
    const double range = joint.upper - joint.lower;
    if (!(range > 0.0) || !(s.limit_margin > 0.0)) return 1.0;
    const double distance = (dq >= 0.0 ? joint.upper - q : q - joint.lower) / range;
    const double p = std::clamp((s.limit_margin - distance) / s.limit_margin, 0.0, 1.0);
    return 1.0 + s.limit_gain * p * p / (1.0 - p + s.limit_epsilon);
}

namespace detail
{

struct TaskError
{
    Eigen::Matrix<double, 6, 1> e;
    double position{0.0};
    double orientation{0.0};
};

inline TaskError taskError(const Eigen::Isometry3d & tip, const Eigen::Isometry3d & target, double weight)
{
    TaskError error;
    const Eigen::Vector3d dp = target.translation() - tip.translation();
    const Eigen::AngleAxisd dr(target.linear() * tip.linear().transpose());
    error.e.head<3>() = dp;
    error.e.tail<3>() = weight * dr.angle() * dr.axis();
    error.position = dp.norm();
    error.orientation = std::abs(dr.angle());
    return error;
}

inline double toward(const Joint & joint, double target, double q)
{
    return joint.wraps ? wrapAngle(target - q) : target - q;
}

inline double bounded(const Joint & joint, double q)
{
    return joint.wraps ? wrapAngle(q) : std::clamp(q, joint.lower, joint.upper);
}

}  // namespace detail

inline Result solve(
    const Kinematics & kinematics, const std::vector<Joint> & joints, const Eigen::VectorXd & seed,
    const Eigen::Isometry3d & target, const Settings & s = {})
{
    const auto n = static_cast<Eigen::Index>(joints.size());
    if (seed.size() != n) throw std::invalid_argument("dls_ik::solve: seed and joints differ in size");

    std::vector<Eigen::Index> active;
    for (Eigen::Index i = 0; i < n; ++i) {
        if (joints[static_cast<size_t>(i)].active) active.push_back(i);
    }
    const auto m = static_cast<Eigen::Index>(active.size());

    Result result;
    result.q = seed;
    for (Eigen::Index i = 0; i < n; ++i) result.q[i] = detail::bounded(joints[static_cast<size_t>(i)], seed[i]);

    Eigen::Isometry3d tip;
    Eigen::MatrixXd jacobian(6, n);
    Eigen::MatrixXd ja(6, m);
    Eigen::VectorXd lambda2(m);
    for (Eigen::Index k = 0; k < m; ++k) {
        const double d = joints[static_cast<size_t>(active[static_cast<size_t>(k)])].damping;
        lambda2[k] = d * d;
    }
    detail::TaskError error;

    // Returns false when the model gives a non-finite pose or Jacobian.
    const auto evaluate = [&](int steps) {
        kinematics(result.q, tip, jacobian);
        if (!tip.matrix().allFinite() || !jacobian.allFinite()) return false;
        error = detail::taskError(tip, target, s.orientation_weight);
        for (Eigen::Index k = 0; k < m; ++k) {
            ja.col(k) = jacobian.col(active[static_cast<size_t>(k)]);
        }
        ja.bottomRows<3>() *= s.orientation_weight;
        if (result.iterations_to_mm < 0 && error.position < 1e-3) result.iterations_to_mm = steps;
        return true;
    };

    const auto handStep = [&]() {
        const Eigen::MatrixXd jtj = ja.transpose() * ja;
        const Eigen::VectorXd jte = ja.transpose() * error.e;
        const auto solveWith = [&](const Eigen::VectorXd & w) {
            Eigen::MatrixXd a = jtj;
            a.diagonal() += lambda2.cwiseProduct(w);
            return Eigen::VectorXd(a.ldlt().solve(jte));
        };
        Eigen::VectorXd dq = solveWith(Eigen::VectorXd::Ones(m));
        for (int r = 0; r < s.limit_refinements; ++r) {
            Eigen::VectorXd w(m);
            for (Eigen::Index k = 0; k < m; ++k) {
                const auto i = active[static_cast<size_t>(k)];
                w[k] = limitWeight(joints[static_cast<size_t>(i)], result.q[i], dq[k], s);
            }
            dq = solveWith(w);
        }
        return dq;
    };

    const auto postureStep = [&]() {
        Eigen::VectorXd want(m);
        for (Eigen::Index k = 0; k < m; ++k) {
            const auto i = active[static_cast<size_t>(k)];
            const Joint & joint = joints[static_cast<size_t>(i)];
            want[k] = std::isfinite(joint.rest) ? joint.gain * detail::toward(joint, joint.rest, result.q[i]) : 0.0;
        }
        const Eigen::JacobiSVD<Eigen::MatrixXd, Eigen::ComputeThinV> svd(ja);
        const Eigen::ArrayXd s2 = svd.singularValues().array().square();
        const Eigen::VectorXd kept = s2 / (s2 + s.null_damping * s.null_damping);
        const Eigen::MatrixXd & v = svd.matrixV();
        return Eigen::VectorXd(want - v * (kept.asDiagonal() * (v.transpose() * want)));
    };

    // Returns the largest change it made to a variable.
    const auto apply = [&](Eigen::VectorXd dq) {
        const double largest = dq.cwiseAbs().maxCoeff();
        if (largest > s.max_step) dq *= s.max_step / largest;
        double moved = 0.0;
        for (Eigen::Index k = 0; k < m; ++k) {
            const auto i = active[static_cast<size_t>(k)];
            const Joint & joint = joints[static_cast<size_t>(i)];
            const double next = detail::bounded(joint, result.q[i] + dq[k]);
            moved = std::max(moved, std::abs(detail::toward(joint, next, result.q[i])));
            result.q[i] = next;
        }
        ++result.iterations;
        return moved;
    };

    const auto within = [&]() {
        return error.position <= s.position_tolerance && error.orientation <= s.orientation_tolerance;
    };

    if (m == 0) {
        if (evaluate(0)) {
            result.position_error = error.position;
            result.orientation_error = error.orientation;
            result.reached = within();
        }
        return result;
    }

    // The hand task and the posture together, until the posture stops changing. A joint
    // the posture pushes into its limit stays clipped there, so the last steps can leave
    // the hand slightly off, which the polish below removes.
    for (int k = 0; k < s.max_iterations; ++k) {
        if (!evaluate(result.iterations)) return result;
        if (apply(handStep() + postureStep()) < s.settled_step) break;
    }
    // The hand task alone, which removes the posture's leak through the soft projector.
    for (int k = 0;; ++k) {
        if (!evaluate(result.iterations)) return result;
        if (within() || k >= s.polish_iterations) break;
        apply(handStep());
    }
    result.position_error = error.position;
    result.orientation_error = error.orientation;
    result.reached = within();
    return result;
}

}  // namespace dls_ik
