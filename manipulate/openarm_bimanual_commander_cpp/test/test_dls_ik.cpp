#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <vector>

#include "../src/dls_ik.hpp"

namespace
{

// A chain in the xy plane. X and Y slide along the map axes and must come first; R turns
// about z. Each joint is followed by a link of its length along the chain's heading.
struct PlanarJoint
{
    enum Type { X, Y, R } type;
    double length;
};

dls_ik::Kinematics planarChain(const std::vector<PlanarJoint> & chain)
{
    return [chain](const Eigen::VectorXd & q, Eigen::Isometry3d & tip, Eigen::MatrixXd & jacobian) {
        Eigen::Vector2d position = Eigen::Vector2d::Zero();
        double heading = 0.0;
        std::vector<Eigen::Vector2d> origins(chain.size());
        for (size_t i = 0; i < chain.size(); ++i) {
            const auto qi = q[static_cast<Eigen::Index>(i)];
            if (chain[i].type == PlanarJoint::X) position.x() += qi;
            if (chain[i].type == PlanarJoint::Y) position.y() += qi;
            origins[i] = position;
            if (chain[i].type == PlanarJoint::R) heading += qi;
            position += chain[i].length * Eigen::Vector2d(std::cos(heading), std::sin(heading));
        }
        tip = Eigen::Translation3d(position.x(), position.y(), 0.0) *
              Eigen::AngleAxisd(heading, Eigen::Vector3d::UnitZ());
        jacobian.setZero(6, static_cast<Eigen::Index>(chain.size()));
        for (size_t i = 0; i < chain.size(); ++i) {
            const auto c = static_cast<Eigen::Index>(i);
            if (chain[i].type == PlanarJoint::X) jacobian(0, c) = 1.0;
            if (chain[i].type == PlanarJoint::Y) jacobian(1, c) = 1.0;
            if (chain[i].type == PlanarJoint::R) {
                const Eigen::Vector2d r = position - origins[i];
                jacobian(0, c) = -r.y();
                jacobian(1, c) = r.x();
                jacobian(5, c) = 1.0;
            }
        }
    };
}

Eigen::Isometry3d planarPose(double x, double y, double heading)
{
    return Eigen::Translation3d(x, y, 0.0) * Eigen::AngleAxisd(heading, Eigen::Vector3d::UnitZ());
}

dls_ik::Joint armJoint(double rest, double lower = -M_PI, double upper = M_PI)
{
    dls_ik::Joint joint;
    joint.damping = dls_ik::kArmDamping;
    joint.lower = lower;
    joint.upper = upper;
    joint.rest = rest;
    joint.gain = dls_ik::kRestGain;
    return joint;
}

dls_ik::Joint baseJoint(double hold, bool heading = false)
{
    dls_ik::Joint joint;
    joint.damping = dls_ik::kBaseDamping;
    joint.wraps = heading;
    joint.rest = hold;
    joint.gain = dls_ik::kHoldGain;
    return joint;
}

Eigen::Vector2d planarTip(const dls_ik::Kinematics & kinematics, const Eigen::VectorXd & q)
{
    Eigen::Isometry3d tip;
    Eigen::MatrixXd jacobian;
    kinematics(q, tip, jacobian);
    return tip.translation().head<2>();
}

// Base pose x, y, heading, then a shoulder 0.1 m ahead of the base centre and two links.
const std::vector<PlanarJoint> kBaseArm = {
    {PlanarJoint::X, 0.0}, {PlanarJoint::Y, 0.0}, {PlanarJoint::R, 0.1},
    {PlanarJoint::R, 0.4}, {PlanarJoint::R, 0.3}};

}  // namespace

TEST(DlsIk, ReachesAPoseWithoutRedundancy)
{
    const auto chain = planarChain({{PlanarJoint::R, 0.4}, {PlanarJoint::R, 0.3}, {PlanarJoint::R, 0.2}});
    const std::vector<dls_ik::Joint> joints = {armJoint(0.0), armJoint(0.5), armJoint(0.5)};
    const auto result = dls_ik::solve(chain, joints, Eigen::Vector3d(0.1, 0.6, 0.6), planarPose(0.45, 0.35, 1.2));
    EXPECT_TRUE(result.reached);
    EXPECT_LT(result.position_error, 1e-4);
    EXPECT_LT(result.orientation_error, 1e-3);
    EXPECT_GE(result.iterations_to_mm, 0);
    EXPECT_LE(result.iterations_to_mm, result.iterations);
}

TEST(DlsIk, PostureSettlesWhereTheSelfMotionIsClosestToRest)
{
    // Four links for a three-dimensional task leave one self-motion. With equal gains the
    // posture term stops where the joints are closest to rest along it, which a scan over
    // the first joint finds by brute force.
    const double l1 = 0.3, l2 = 0.3, l3 = 0.25, l4 = 0.15;
    const auto chain = planarChain(
        {{PlanarJoint::R, l1}, {PlanarJoint::R, l2}, {PlanarJoint::R, l3}, {PlanarJoint::R, l4}});
    const Eigen::Vector4d rest(0.2, 0.9, 0.7, -0.4);
    const std::vector<dls_ik::Joint> joints = {
        armJoint(rest[0]), armJoint(rest[1]), armJoint(rest[2]), armJoint(rest[3])};
    const double x = 0.55, y = 0.3, heading = 0.4;
    const auto result = dls_ik::solve(chain, joints, Eigen::Vector4d(0.0, 0.5, 0.5, 0.0), planarPose(x, y, heading));
    ASSERT_TRUE(result.reached);

    const Eigen::Vector2d wrist(x - l4 * std::cos(heading), y - l4 * std::sin(heading));
    double best = std::numeric_limits<double>::infinity();
    Eigen::Vector4d closest = Eigen::Vector4d::Zero();
    for (double q1 = -M_PI; q1 < M_PI; q1 += 1e-4) {
        const Eigen::Vector2d d = wrist - l1 * Eigen::Vector2d(std::cos(q1), std::sin(q1));
        const double c3 = (d.squaredNorm() - l2 * l2 - l3 * l3) / (2.0 * l2 * l3);
        if (std::abs(c3) > 1.0) continue;
        for (const double sign : {1.0, -1.0}) {
            const double q3 = sign * std::acos(c3);
            const double q12 =
                std::atan2(d.y(), d.x()) - std::atan2(l3 * std::sin(q3), l2 + l3 * std::cos(q3));
            const Eigen::Vector4d q(
                q1, dls_ik::wrapAngle(q12 - q1), q3, dls_ik::wrapAngle(heading - q12 - q3));
            const double distance = (q - rest).norm();
            if (distance < best) {
                best = distance;
                closest = q;
            }
        }
    }
    EXPECT_NEAR((result.q - closest).cwiseAbs().maxCoeff(), 0.0, 0.01)
        << "solved " << result.q.transpose() << ", closest to rest " << closest.transpose();
}

TEST(DlsIk, HeldBaseCannotReachWhatTheFreeBaseCan)
{
    const auto chain = planarChain(kBaseArm);
    const Eigen::VectorXd seed = (Eigen::VectorXd(5) << 0.0, 0.0, 0.0, 0.3, 0.6).finished();
    std::vector<dls_ik::Joint> joints = {
        baseJoint(0.0), baseJoint(0.0), baseJoint(0.0, true), armJoint(0.3), armJoint(0.6)};
    const auto far = planarPose(1.4, 0.4, 0.0);

    for (int i = 0; i < 3; ++i) joints[static_cast<size_t>(i)].active = false;
    const auto held = dls_ik::solve(chain, joints, seed, far);
    EXPECT_FALSE(held.reached);
    EXPECT_GT(held.position_error, 0.5);
    EXPECT_EQ(held.q.head<3>(), seed.head<3>());

    for (int i = 0; i < 3; ++i) joints[static_cast<size_t>(i)].active = true;
    const auto free = dls_ik::solve(chain, joints, seed, far);
    EXPECT_TRUE(free.reached);
    EXPECT_GT(free.q[0], 0.4);
}

TEST(DlsIk, BaseAndArmSettleWhereTheirPullsBalance)
{
    // The base pulled to where it stands and the arm to rest, at equal gains, share a
    // two-dimensional self-motion. The posture stops where the summed squared distance,
    // metres and radians alike, is smallest along it. A scan over the heading and the first
    // arm joint, which fix the rest of the pose, finds that point by brute force.
    const auto chain = planarChain(kBaseArm);
    const Eigen::VectorXd hold = (Eigen::VectorXd(5) << 0.0, 0.0, 0.0, 0.3, 0.6).finished();
    const std::vector<dls_ik::Joint> joints = {
        baseJoint(hold[0]), baseJoint(hold[1]), baseJoint(hold[2], true), armJoint(hold[3]), armJoint(hold[4])};
    const double x = 0.55, y = 0.35, heading = 0.8;
    const auto result = dls_ik::solve(chain, joints, hold, planarPose(x, y, heading));
    ASSERT_TRUE(result.reached);

    const auto poseAt = [&](double yaw, double q1) {
        const double q2 = dls_ik::wrapAngle(heading - yaw - q1);
        const Eigen::Vector2d base = Eigen::Vector2d(x, y) -
                                     0.1 * Eigen::Vector2d(std::cos(yaw), std::sin(yaw)) -
                                     0.4 * Eigen::Vector2d(std::cos(yaw + q1), std::sin(yaw + q1)) -
                                     0.3 * Eigen::Vector2d(std::cos(heading), std::sin(heading));
        return (Eigen::VectorXd(5) << base.x(), base.y(), yaw, q1, q2).finished();
    };
    const auto distance = [&](const Eigen::VectorXd & q) {
        Eigen::VectorXd d = q - hold;
        d[2] = dls_ik::wrapAngle(d[2]);
        return d.squaredNorm();
    };
    double best = std::numeric_limits<double>::infinity();
    Eigen::Vector2d at = Eigen::Vector2d::Zero();
    for (double step : {1e-2, 1e-4}) {
        const Eigen::Vector2d centre = at;
        const double half = step == 1e-2 ? M_PI : 0.02;
        for (double yaw = centre.x() - half; yaw <= centre.x() + half; yaw += step) {
            for (double q1 = centre.y() - half; q1 <= centre.y() + half; q1 += step) {
                const double d = distance(poseAt(yaw, q1));
                if (d < best) {
                    best = d;
                    at = {yaw, q1};
                }
            }
        }
    }
    const Eigen::VectorXd closest = poseAt(at.x(), at.y());
    EXPECT_NEAR((result.q - closest).cwiseAbs().maxCoeff(), 0.0, 0.01)
        << "solved " << result.q.transpose() << ", closest to the pulls " << closest.transpose();
}

TEST(DlsIk, HeadingWrapsAcrossPi)
{
    // The base faces just short of +pi and the target is behind its left shoulder, so the
    // heading has to cross pi. It comes back wrapped, and the hand still reaches.
    const auto chain = planarChain(kBaseArm);
    const Eigen::VectorXd seed = (Eigen::VectorXd(5) << 0.0, 0.0, 3.1, 0.3, 0.6).finished();
    const std::vector<dls_ik::Joint> joints = {
        baseJoint(0.0), baseJoint(0.0), baseJoint(-3.0, true), armJoint(0.3), armJoint(0.6)};
    const Eigen::Isometry3d target = planarPose(-0.55, -0.2, -2.3);
    const auto result = dls_ik::solve(chain, joints, seed, target);
    ASSERT_TRUE(result.reached);
    EXPECT_LE(std::abs(result.q[2]), M_PI);
    EXPECT_LT(std::abs(dls_ik::wrapAngle(result.q[2] - -3.0)), 0.5);
    EXPECT_LT((planarTip(chain, result.q) - target.translation().head<2>()).norm(), 1e-4);
}

TEST(DlsIk, JointLimitsHoldWhileTheOthersReach)
{
    // The second joint would sit at about 1.2 rad without a limit. Capped at 0.5 rad, the
    // redundant chain still reaches, with that joint inside its range.
    const auto chain = planarChain(
        {{PlanarJoint::R, 0.3}, {PlanarJoint::R, 0.3}, {PlanarJoint::R, 0.25}, {PlanarJoint::R, 0.15}});
    const std::vector<dls_ik::Joint> joints = {
        armJoint(0.0), armJoint(1.2, -0.5, 0.5), armJoint(0.6), armJoint(0.0)};
    const auto result =
        dls_ik::solve(chain, joints, Eigen::Vector4d(0.0, 0.3, 0.3, 0.0), planarPose(0.35, 0.45, 1.6));
    ASSERT_TRUE(result.reached);
    EXPECT_LE(result.q[1], 0.5 + 1e-12);
    EXPECT_GE(result.q[1], -0.5 - 1e-12);
}

TEST(DlsIk, ReportsAnUnreachableTarget)
{
    const auto chain = planarChain({{PlanarJoint::R, 0.4}, {PlanarJoint::R, 0.3}, {PlanarJoint::R, 0.2}});
    const std::vector<dls_ik::Joint> joints = {armJoint(0.0), armJoint(0.5), armJoint(0.5)};
    const auto result = dls_ik::solve(chain, joints, Eigen::Vector3d(0.1, 0.6, 0.6), planarPose(1.2, 0.3, 0.0));
    EXPECT_FALSE(result.reached);
    EXPECT_GT(result.position_error, 0.2);
    EXPECT_TRUE(result.q.allFinite());
}

TEST(DlsIk, LimitWeightRisesOnlyTowardANearLimit)
{
    const dls_ik::Settings s;
    const dls_ik::Joint joint = armJoint(0.0, -1.0, 1.0);
    EXPECT_DOUBLE_EQ(dls_ik::limitWeight(joint, 0.0, 0.1, s), 1.0);
    EXPECT_GT(dls_ik::limitWeight(joint, 0.9, 0.1, s), 1.0);
    EXPECT_DOUBLE_EQ(dls_ik::limitWeight(joint, 0.9, -0.1, s), 1.0);
    EXPECT_GT(dls_ik::limitWeight(joint, 0.99, 0.1, s), dls_ik::limitWeight(joint, 0.9, 0.1, s));
    EXPECT_DOUBLE_EQ(dls_ik::limitWeight(baseJoint(0.0, true), 3.1, 0.1, s), 1.0);
}

TEST(DlsIk, SameSolutionMeasuresAHeadingTheShortWay)
{
    const std::vector<dls_ik::Joint> joints = {baseJoint(0.0, true), armJoint(0.0)};
    const Eigen::Vector2d a(3.1415, 0.5);
    EXPECT_TRUE(dls_ik::sameSolution(joints, a, Eigen::Vector2d(-3.1415, 0.5), 1e-3));
    EXPECT_FALSE(dls_ik::sameSolution(joints, a, Eigen::Vector2d(3.1415, 0.502), 1e-3));
    EXPECT_FALSE(dls_ik::sameSolution(joints, a, Eigen::Vector2d(3.1415, std::nan("")), 1e-3));
    // An arm joint does not wrap: 2 pi apart is not the same.
    EXPECT_FALSE(dls_ik::sameSolution(joints, a, Eigen::Vector2d(3.1415, 0.5 - 2.0 * M_PI), 1e-3));
    EXPECT_FALSE(dls_ik::sameSolution(joints, a, Eigen::Vector3d(3.1415, 0.5, 0.0), 1e-3));
    EXPECT_FALSE(dls_ik::sameSolution({joints[0]}, a, a, 1e-3));
}
