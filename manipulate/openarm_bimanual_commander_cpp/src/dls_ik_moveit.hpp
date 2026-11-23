// The kinematics of one MoveIt joint model group, from its root to one link, for
// dls_ik::solve().
//
// The Jacobian is built here from the link transforms rather than taken from
// RobotState::getJacobian, so that the planar base's columns have a definition this file
// states and test_dls_ik_moveit checks against finite differences: x and y move the base
// along the planar joint's parent axes, and theta turns it about the parent's z through the
// base origin.

#pragma once

#include <moveit/robot_model/planar_joint_model.hpp>
#include <moveit/robot_model/prismatic_joint_model.hpp>
#include <moveit/robot_model/revolute_joint_model.hpp>
#include <moveit/robot_model/robot_model.hpp>
#include <moveit/robot_state/robot_state.hpp>

#include <cmath>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "dls_ik.hpp"

namespace dls_ik
{

// Neither constant is in the report; both were chosen on the planning benchmark's table
// targets.
//
// solve() clamps a joint at its bound, and the null-space pull can hold it there, while
// WholeBodyOption rejects a goal with an arm joint within 0.01 rad of a stop. The arm is
// therefore solved this far inside its stops. Without the margin most whole-body solutions
// ended on a stop; 0.05 lost the downward targets.
constexpr double kLimitMargin = 0.03;
// The pull of the base's heading toward a given heading. At kHoldGain the other posture terms
// outweigh it and the base keeps the heading it had.
constexpr double kHeadingGain = 0.5;

// The joints a solve may move: the arm alone, the arm and the lift, or those and the base.
// The report's eq. 41 holds the others by dropping their columns.
enum class Free { Arm, ArmAndLift, WholeBody };

class MoveItChain
{
public:
    MoveItChain(const moveit::core::RobotModelConstPtr & model, const std::string & group, const std::string & tip)
    : model_(model), state_(model)
    {
        group_ = model->getJointModelGroup(group);
        tip_ = model->getLinkModel(tip);
        if (!group_ || !tip_) throw std::invalid_argument("dls_ik: no group '" + group + "' or link '" + tip + "'");
        state_.setToDefaultValues();
        state_.copyJointGroupPositions(group_, defaults_);
        variables_ = group_->getVariableNames();

        // Every joint that moves the tip must be a variable of the group, or the Jacobian
        // would leave out a column and the solve would aim with the wrong model.
        for (const auto * link = tip_; link; link = link->getParentLinkModel()) {
            const auto * joint = link->getParentJointModel();
            if (!joint || joint->getType() == moveit::core::JointModel::FIXED) continue;
            if (joint->getMimic() || !group_->hasJointModel(joint->getName())) {
                throw std::invalid_argument(
                    "dls_ik: joint '" + joint->getName() + "' moves '" + tip + "' but is not a variable of '" + group +
                    "'");
            }
            const auto type = joint->getType();
            if (type != moveit::core::JointModel::PLANAR && type != moveit::core::JointModel::PRISMATIC &&
                type != moveit::core::JointModel::REVOLUTE) {
                throw std::invalid_argument("dls_ik: joint '" + joint->getName() + "' has an unsupported type");
            }
            chain_.push_back({joint, group_->getVariableGroupIndex(joint->getName())});
        }
    }

    const std::vector<std::string> & variables() const { return variables_; }

    // The first of the group's variables that `values` gives no finite value for, or an
    // empty string when it gives every one. vector() and joints() put the model default in
    // place of a missing value, which is wrong for a state read from the robot.
    std::string unknown(const std::map<std::string, double> & values) const
    {
        for (const auto & name : variables_) {
            const auto known = values.find(name);
            if (known == values.end() || !std::isfinite(known->second)) return name;
        }
        return "";
    }

    // Each variable's joint for solve(). Limits come from the model, kLimitMargin inside them
    // for the revolute arm, and the damping from the report's Table 2: the planar base and the
    // prismatic lift take kBaseDamping, the revolute arm kArmDamping. An arm joint is pulled
    // toward `rest`; a joint `rest` does not name, and the base and the lift, are held near
    // `current`, except the base's heading, which is drawn toward `heading` with kHeadingGain
    // when one is given.
    std::vector<Joint> joints(
        const std::map<std::string, double> & current, const std::map<std::string, double> & rest, Free free,
        std::optional<double> heading = std::nullopt) const
    {
        std::vector<Joint> joints(variables_.size());
        for (size_t i = 0; i < variables_.size(); ++i) {
            const std::string & name = variables_[i];
            Joint & joint = joints[i];
            const auto & bounds = model_->getVariableBounds(name);
            if (bounds.position_bounded_) {
                joint.lower = bounds.min_position_;
                joint.upper = bounds.max_position_;
            }
            const auto type = model_->getJointOfVariable(name)->getType();
            const double now = valueOf(i, current);
            const auto resting = rest.find(name);
            if (type == moveit::core::JointModel::PLANAR) {
                joint.damping = kBaseDamping;
                joint.active = free == Free::WholeBody;
                joint.wraps = name.size() >= 6 && name.compare(name.size() - 6, 6, "/theta") == 0;
                if (joint.wraps) {
                    joint.lower = -std::numeric_limits<double>::infinity();
                    joint.upper = std::numeric_limits<double>::infinity();
                }
            } else if (type == moveit::core::JointModel::PRISMATIC) {
                joint.damping = kBaseDamping;
                joint.active = free != Free::Arm;
            } else {
                joint.damping = kArmDamping;
                if (bounds.position_bounded_ && joint.upper - joint.lower > 2.0 * kLimitMargin) {
                    joint.lower += kLimitMargin;
                    joint.upper -= kLimitMargin;
                }
            }
            const bool arm = type == moveit::core::JointModel::REVOLUTE && resting != rest.end();
            const bool turned = joint.wraps && heading;
            joint.rest = arm ? resting->second : turned ? *heading : now;
            joint.gain = arm ? kRestGain : turned ? kHeadingGain : kHoldGain;
        }
        return joints;
    }

    // The group's variables in solve()'s order, from `values` or else the model default.
    Eigen::VectorXd vector(const std::map<std::string, double> & values) const
    {
        Eigen::VectorXd q(static_cast<Eigen::Index>(variables_.size()));
        for (size_t i = 0; i < variables_.size(); ++i) q[static_cast<Eigen::Index>(i)] = valueOf(i, values);
        return q;
    }

    std::map<std::string, double> named(const Eigen::VectorXd & q) const
    {
        std::map<std::string, double> values;
        for (size_t i = 0; i < variables_.size(); ++i) values[variables_[i]] = q[static_cast<Eigen::Index>(i)];
        return values;
    }

    void kinematics(const Eigen::VectorXd & q, Eigen::Isometry3d & tip, Eigen::MatrixXd & jacobian)
    {
        state_.setJointGroupPositions(group_, q);
        state_.updateLinkTransforms();
        tip = state_.getGlobalLinkTransform(tip_);
        const Eigen::Vector3d p = tip.translation();
        jacobian.setZero(6, q.size());
        for (const auto & [joint, column] : chain_) {
            const Eigen::Isometry3d & frame = state_.getGlobalLinkTransform(joint->getChildLinkModel());
            switch (joint->getType()) {
                case moveit::core::JointModel::PLANAR: {
                    const auto * parent = joint->getParentLinkModel();
                    const Eigen::Matrix3d axes = parent ? Eigen::Matrix3d(state_.getGlobalLinkTransform(parent).linear())
                                                        : Eigen::Matrix3d::Identity();
                    jacobian.block<3, 1>(0, column) = axes.col(0);
                    jacobian.block<3, 1>(0, column + 1) = axes.col(1);
                    jacobian.block<3, 1>(0, column + 2) = axes.col(2).cross(p - frame.translation());
                    jacobian.block<3, 1>(3, column + 2) = axes.col(2);
                    break;
                }
                case moveit::core::JointModel::PRISMATIC: {
                    const auto * prismatic = static_cast<const moveit::core::PrismaticJointModel *>(joint);
                    jacobian.block<3, 1>(0, column) = frame.linear() * prismatic->getAxis();
                    break;
                }
                default: {
                    const auto * revolute = static_cast<const moveit::core::RevoluteJointModel *>(joint);
                    const Eigen::Vector3d axis = frame.linear() * revolute->getAxis();
                    jacobian.block<3, 1>(0, column) = axis.cross(p - frame.translation());
                    jacobian.block<3, 1>(3, column) = axis;
                    break;
                }
            }
        }
    }

    Kinematics function()
    {
        return [this](const Eigen::VectorXd & q, Eigen::Isometry3d & tip, Eigen::MatrixXd & jacobian) {
            kinematics(q, tip, jacobian);
        };
    }

private:
    struct Link
    {
        const moveit::core::JointModel * joint;
        int column;
    };

    double valueOf(size_t i, const std::map<std::string, double> & values) const
    {
        const auto known = values.find(variables_[i]);
        return known != values.end() ? known->second : defaults_[static_cast<Eigen::Index>(i)];
    }

    moveit::core::RobotModelConstPtr model_;
    moveit::core::RobotState state_;
    Eigen::VectorXd defaults_;
    const moveit::core::JointModelGroup * group_{nullptr};
    const moveit::core::LinkModel * tip_{nullptr};
    std::vector<std::string> variables_;
    std::vector<Link> chain_;
};

}  // namespace dls_ik
