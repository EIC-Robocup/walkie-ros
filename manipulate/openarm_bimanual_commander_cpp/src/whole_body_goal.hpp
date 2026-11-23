// Choice of the goal state of a whole-body goal, shared by the commander
// (whole_body_option.hpp) and the planning benchmark (benchmark_planning.cpp), so
// that both choose the same goal.
//
// A candidate is a sampled base pose with an IK solution of the arm and the lift. Its
// cost is a weighted sum of how far the base, the lift and each arm joint move from the
// current state, how far the arm ends from a rest posture, and how far the base ends up
// turned away from the target. See "Tune whole-body goals" in
// docs/guides/manipulation.md.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <map>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace whole_body_goal
{
using BasePose = std::array<double, 3>;  // x, y, yaw in map
using Position = std::array<double, 2>;  // x, y in map
using Joints = std::map<std::string, double>;

constexpr std::size_t kArmJoints = 7;

// Defaults of the commander's whole_body_rest_state, whole_body_candidates and
// whole_body_view_frame parameters, and of the benchmark's presets. The
// whole_body_weight_* defaults are those of Weights.
inline constexpr char kDefaultRestState[] = "rest_pose";
inline constexpr std::size_t kDefaultCandidates = 8;
inline constexpr char kDefaultViewFrame[] = "zed_head_left_camera_frame";

// Arm-only IK for a goal within this height of the hand holds the lift where it is
// before it lets the lift move, in metres.
inline constexpr double kHoldLiftMaxHeightChange = 0.05;

// Whether arm-only IK tries the lift held at its height before the lift free. Holding it
// keeps a goal that turns the hand in place from lowering the lift: TRAC-IK counts a
// metre of lift like a radian of an arm joint, so the lift is its cheapest way to move
// the wrist. A goal well above or below the hand frees the lift first, because the arm
// alone makes up the height by folding the elbow under the hand. In the Chula
// simulation, a side grasp's pre-grasp 0.39 m above the hand, solved with the lift held,
// left the forearm at the table top's height, and the straight approach that followed
// stopped where the forearm met the table. Nothing is known of the hand when its
// transform is missing, and the lift then goes free first, as it did before the hold.
inline bool holdLiftFirst(double goal_z, std::optional<double> hand_z)
{
    return hand_z && std::abs(goal_z - *hand_z) <= kHoldLiftMaxHeightChange;
}

// Cost per unit of motion from the current state: per metre for base_xy and lift, per
// radian for the others. arm[i] is joint i + 1 of the reaching arm. rest[i] is per radian
// between joint i + 1 and the rest posture. In the planning benchmark, rest weights from
// 0.2 to 0.5 on every joint ended goals equally near rest_pose, and 0.1 less near.
// facing is per radian between the base's heading at the goal and its bearing to the
// target, which keeps the target in front of the robot and its head camera.
struct Weights
{
    double base_xy{1.0};
    double base_yaw{0.0};
    double lift{0.0};
    std::array<double, kArmJoints> arm{};
    std::array<double, kArmJoints> rest{0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3};
    double facing{0.0};
};

inline double sum(const std::array<double, kArmJoints> & values)
{
    double total = 0.0;
    for (const double v : values) total += v;
    return total;
}

// How far a candidate moves each part, before weighting.
struct Motion
{
    double base_xy{0.0};
    double base_yaw{0.0};
    double lift{0.0};
    std::array<double, kArmJoints> arm{};
    std::array<double, kArmJoints> rest{};  // each arm joint's distance from the rest posture
    double facing{0.0};                     // the base's heading at the goal off its bearing to the target

    double armTotal() const { return sum(arm); }
    double restTotal() const { return sum(rest); }
};

// Tiers in order of preference: see sampleBasePoses. in_view marks a pose within the view
// limit, whichever tier drew it.
struct BaseSample
{
    BasePose pose;
    int tier;
    bool in_view{false};
};

struct Candidate
{
    BasePose base;
    Joints joints;  // the arm and the lift
    Motion motion;
    double cost;
};

// The index of an arm joint in Weights::arm, or -1 for any other joint.
inline int armJointIndex(const std::string & name)
{
    for (const std::string prefix : {"openarm_left_joint", "openarm_right_joint"}) {
        if (name.size() == prefix.size() + 1 && name.compare(0, prefix.size(), prefix) == 0) {
            const char digit = name.back();
            if (digit >= '1' && digit < static_cast<char>('1' + kArmJoints)) return digit - '1';
        }
    }
    return -1;
}

// The angle from the base's heading to the bearing to the target from `camera`, a point
// in base_footprint, 0 to pi. The head camera tilts but does not pan, so its axis keeps
// the base's heading, and this is how far off its image centre the target is, sideways.
inline double viewAngle(const BasePose & base, const Position & camera, const Position & target)
{
    const double c = std::cos(base[2]);
    const double s = std::sin(base[2]);
    const double x = base[0] + c * camera[0] - s * camera[1];
    const double y = base[1] + s * camera[0] + c * camera[1];
    return std::abs(std::remainder(std::atan2(target[1] - y, target[0] - x) - base[2], 2.0 * M_PI));
}

// The angle from the base's heading to its bearing to the target, 0 to pi.
inline double facingError(const BasePose & base, const Position & target)
{
    return viewAngle(base, {0.0, 0.0}, target);
}

// The full-body IK leaves the base's heading alone for a target nearer the base's centre
// than this, in metres. There the bearing swings with every centimetre the base moves, and
// at the centre it has no value.
inline constexpr double kMinBearingDistance = 0.3;

// The heading the full-body IK draws the base toward: its bearing to the target, or none
// for a target within kMinBearingDistance of the base.
inline std::optional<double> headingToward(const BasePose & base, const Position & target)
{
    const double dx = target[0] - base[0];
    const double dy = target[1] - base[1];
    if (std::hypot(dx, dy) < kMinBearingDistance) return std::nullopt;
    return std::atan2(dy, dx);
}

// A limit on viewAngle for sampled base poses: the head camera's position in
// base_footprint, and the largest angle in radians.
struct ViewLimit
{
    Position camera;
    double max_angle;
};

// The cost terms that depend on the base pose alone.
inline double baseCost(const Weights & w, const BasePose & from, const BasePose & to, const Position & target)
{
    return w.base_xy * std::hypot(to[0] - from[0], to[1] - from[1]) +
           w.base_yaw * std::abs(std::remainder(to[2] - from[2], 2.0 * M_PI)) + w.facing * facingError(to, target);
}

// Joints missing from `current` or `rest` count as no motion.
inline Motion measure(
    const BasePose & from, const BasePose & to, const Position & target, const Joints & current, const Joints & goal,
    const Joints & rest)
{
    Motion m;
    m.base_xy = std::hypot(to[0] - from[0], to[1] - from[1]);
    m.base_yaw = std::abs(std::remainder(to[2] - from[2], 2.0 * M_PI));
    m.facing = facingError(to, target);
    for (const auto & [name, value] : goal) {
        const auto now = current.find(name);
        const double moved = now == current.end() ? 0.0 : std::abs(value - now->second);
        if (name == "lift_joint") {
            m.lift = moved;
            continue;
        }
        const int index = armJointIndex(name);
        if (index < 0) continue;
        m.arm[static_cast<std::size_t>(index)] = moved;
        const auto preferred = rest.find(name);
        if (preferred != rest.end()) m.rest[static_cast<std::size_t>(index)] = std::abs(value - preferred->second);
    }
    return m;
}

inline double cost(const Weights & w, const Motion & m)
{
    double total = w.base_xy * m.base_xy + w.base_yaw * m.base_yaw + w.facing * m.facing + w.lift * m.lift;
    for (std::size_t i = 0; i < kArmJoints; ++i) total += w.arm[i] * m.arm[i] + w.rest[i] * m.rest[i];
    return total;
}

// Base poses that put the arm's shoulder behind the hand, cheapest base motion first
// within each tier. Reach and heading vary together, because the shoulder is off the base
// centre. The first tier keeps to where IK finds usable goals, measured for a hand
// pointing forward at about 1 m: the shoulder 0.3 to 0.6 m behind the hand, the hand
// mostly on the arm's own side of the shoulder, and the body turned up to 1 rad away from
// that side, which keeps the target near the head camera's view. The second tier is
// wider, for other hand orientations. hand_z is the goal orientation's z axis in map, and
// shoulder is the shoulder's position in base_footprint.
//
// With a view limit, two tiers that keep the target within view->max_angle of the head
// camera's axis come before those two, so the robot faces what it reaches for, and a goal
// that no pose in view reaches still gets the two tiers it got without the limit, drawn
// from the same ranges. Keeping the target in view turns the body toward the arm's side,
// so these tiers draw from turns up to 1.5 rad that way, keep only the poses in view, and
// give up after kViewDrawsPerSample draws per pose. A pose of the last two tiers that
// happens to be in view is marked in view too. Without a limit, the poses are the same as
// before the limit existed, for the same random state.
inline constexpr int kSamplesPerTier = 40;
inline constexpr int kViewDrawsPerSample = 25;

inline std::vector<BaseSample> sampleBasePoses(
    double goal_x, double goal_y, double hand_z_x, double hand_z_y, const BasePose & from, double shoulder_x,
    double shoulder_y, const Weights & w, std::mt19937 & rng, const std::optional<ViewLimit> & view = std::nullopt)
{
    // Base behind the hand when the hand points sideways enough, otherwise on the line
    // to the target.
    const double approach = std::hypot(hand_z_x, hand_z_y) > 0.3 ? std::atan2(hand_z_y, hand_z_x)
                                                                  : std::atan2(goal_y - from[1], goal_x - from[0]);
    // Mirrors the first tier for the arm on the other side.
    const double side = shoulder_y >= 0.0 ? 1.0 : -1.0;
    const Position target{goal_x, goal_y};

    struct Tier
    {
        double reach_min, reach_max, around_min, around_max, turn_min, turn_max;
        bool in_view;
    };
    std::vector<Tier> tiers;
    if (view) {
        tiers.push_back({0.30, 0.60, -0.4, 0.8, -1.0, 1.5, true});
        tiers.push_back({0.20, 0.70, -0.8, 0.8, -1.5, 1.5, true});
    }
    tiers.push_back({0.30, 0.60, -0.4, 0.8, -1.0, 0.0, false});
    tiers.push_back({0.20, 0.70, -0.8, 0.8, -1.5, 1.5, false});
    std::vector<BaseSample> samples;
    for (std::size_t t = 0; t < tiers.size(); ++t) {
        const auto & range = tiers[t];
        std::uniform_real_distribution<double> reach(range.reach_min, range.reach_max);
        std::uniform_real_distribution<double> around(range.around_min, range.around_max);
        std::uniform_real_distribution<double> turn(range.turn_min, range.turn_max);
        const auto first = static_cast<std::ptrdiff_t>(samples.size());
        const int draws = range.in_view ? kSamplesPerTier * kViewDrawsPerSample : kSamplesPerTier;
        int kept = 0;
        for (int i = 0; i < draws && kept < kSamplesPerTier; ++i) {
            const double r = reach(rng);
            const double a = approach + side * around(rng);
            const double yaw = approach + side * turn(rng);
            const BasePose pose{
                goal_x - r * std::cos(a) - (std::cos(yaw) * shoulder_x - std::sin(yaw) * shoulder_y),
                goal_y - r * std::sin(a) - (std::sin(yaw) * shoulder_x + std::cos(yaw) * shoulder_y),
                std::remainder(yaw, 2.0 * M_PI)};
            const bool in_view = view && viewAngle(pose, view->camera, target) <= view->max_angle;
            if (range.in_view && !in_view) continue;
            samples.push_back({pose, static_cast<int>(t), in_view});
            ++kept;
        }
        std::stable_sort(samples.begin() + first, samples.end(), [&](const BaseSample & a, const BaseSample & b) {
            return baseCost(w, from, a.pose, target) < baseCost(w, from, b.pose, target);
        });
    }
    return samples;
}

// Hands out the candidates of `samples` one at a time, cheapest first, and solves IK only
// as far as that needs. The caller asks for the next candidate when a plan to the last
// one fails.
//
// It holds up to `max_candidates` solved candidates that were not handed out yet, and
// hands out the cheapest of them. Before that it solves samples in order until the hold is
// full, the tier ends, or a sample's base cost alone reaches the cheapest total held: the
// samples of a tier are sorted by base cost and the other terms are never negative, so no
// later sample in the tier can be cheaper. The candidates of a tier are all handed out
// before the next tier is solved. When only the base terms have weight, each candidate is
// the next usable sample, nearest first, and the search costs no extra IK call.
class CandidateSearch
{
public:
    CandidateSearch(
        std::vector<BaseSample> samples, const Weights & w, const BasePose & from, const Position & target,
        Joints current, Joints rest, std::size_t max_candidates)
    : samples_(std::move(samples)),
      w_(w),
      from_(from),
      target_(target),
      current_(std::move(current)),
      rest_(std::move(rest)),
      max_candidates_(std::max<std::size_t>(1, max_candidates))
    {
    }

    // solve(pose, joints) returns whether the sample has a usable IK solution and fills
    // joints with it. Returns nothing once every sample was solved and handed out.
    template <typename Solve>
    std::optional<Candidate> next(Solve && solve)
    {
        while (next_ < samples_.size() && held_.size() < max_candidates_) {
            const BaseSample & sample = samples_[next_];
            if (!held_.empty() &&
                (sample.tier != tier_ || baseCost(w_, from_, sample.pose, target_) >= cheapest()->cost)) {
                break;
            }
            ++next_;
            Joints joints;
            if (!solve(sample.pose, joints)) continue;
            Candidate candidate{sample.pose, std::move(joints), {}, 0.0};
            candidate.motion = measure(from_, sample.pose, target_, current_, candidate.joints, rest_);
            candidate.cost = cost(w_, candidate.motion);
            tier_ = sample.tier;
            held_.push_back(std::move(candidate));
        }
        if (held_.empty()) return std::nullopt;
        const auto best = cheapest();
        Candidate candidate = std::move(*best);
        held_.erase(best);
        return candidate;
    }

private:
    // The first of equal costs, which has the lower base cost.
    std::vector<Candidate>::iterator cheapest()
    {
        return std::min_element(held_.begin(), held_.end(), [](const Candidate & a, const Candidate & b) {
            return a.cost < b.cost;
        });
    }

    std::vector<BaseSample> samples_;
    Weights w_;
    BasePose from_;
    Position target_;
    Joints current_;
    Joints rest_;
    std::size_t max_candidates_;
    std::size_t next_{0};
    int tier_{-1};
    std::vector<Candidate> held_;
};

// A CandidateSearch over the samples in view, then one over the others, each handing out
// at most `attempts` candidates. Plans that fail at poses in view never use up the
// attempts a goal gets without the view limit. Without a limit, no sample is in view and
// this is one CandidateSearch.
class ViewFirstSearch
{
public:
    ViewFirstSearch(
        const std::vector<BaseSample> & samples, const Weights & w, const BasePose & from, const Position & target,
        const Joints & current, const Joints & rest, std::size_t max_candidates, int attempts)
    : attempts_(attempts)
    {
        std::vector<BaseSample> in_view;
        std::vector<BaseSample> others;
        for (const auto & sample : samples) (sample.in_view ? in_view : others).push_back(sample);
        searches_.emplace_back(std::move(in_view), w, from, target, current, rest, max_candidates);
        searches_.emplace_back(std::move(others), w, from, target, current, rest, max_candidates);
    }

    // As CandidateSearch::next.
    template <typename Solve>
    std::optional<Candidate> next(Solve && solve)
    {
        for (; group_ < searches_.size(); ++group_, handed_ = 0) {
            if (handed_ >= attempts_) continue;
            if (auto candidate = searches_[group_].next(solve)) {
                ++handed_;
                return candidate;
            }
        }
        return std::nullopt;
    }

private:
    int attempts_;
    std::vector<CandidateSearch> searches_;
    std::size_t group_{0};
    int handed_{0};
};

}  // namespace whole_body_goal
