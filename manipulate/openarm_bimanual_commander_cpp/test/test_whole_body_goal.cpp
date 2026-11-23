// Unit tests of the whole-body goal ranking in src/whole_body_goal.hpp.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <map>
#include <optional>
#include <random>
#include <tuple>
#include <vector>

#include "../src/whole_body_goal.hpp"

namespace
{
using whole_body_goal::BasePose;
using whole_body_goal::BaseSample;
using whole_body_goal::Joints;
using whole_body_goal::Position;
using whole_body_goal::Weights;

const BasePose kOrigin{0.0, 0.0, 0.0};
// Straight ahead of every sample of line(), which all face along x.
const Position kTarget{2.0, 0.0};

// Samples on the x axis at the given distances, all in tier 0 unless a tier is given.
std::vector<BaseSample> line(const std::vector<double> & xs, const std::vector<int> & tiers = {})
{
    std::vector<BaseSample> samples;
    for (std::size_t i = 0; i < xs.size(); ++i) {
        samples.push_back({{xs[i], 0.0, 0.0}, tiers.empty() ? 0 : tiers[i]});
    }
    return samples;
}

// A solver that returns `arm[i]` for openarm_left_joint1 at sample i, or fails where
// `usable[i]` is false, and records the samples it was called for.
struct FakeSolver
{
    std::vector<double> arm;
    std::vector<bool> usable;
    std::vector<double> called;

    bool operator()(const BasePose & pose, Joints & joints)
    {
        called.push_back(pose[0]);
        const auto i = static_cast<std::size_t>(std::lround(pose[0] * 10.0)) - 1;
        if (!usable.empty() && !usable[i]) return false;
        joints = {{"openarm_left_joint1", arm[i]}, {"lift_joint", 0.0}};
        return true;
    }
};

const Joints kCurrent{{"openarm_left_joint1", 0.0}, {"lift_joint", 0.0}};
const Joints kRest{{"openarm_left_joint1", 0.0}};

// Weight on base travel alone, so the costs in the tests do not depend on the defaults.
const Weights kBaseOnly{1.0, 0.0, 0.0, {}, {}, 0.0};

TEST(WholeBodyGoal, ArmJointIndexCoversBothArms)
{
    EXPECT_EQ(whole_body_goal::armJointIndex("openarm_left_joint1"), 0);
    EXPECT_EQ(whole_body_goal::armJointIndex("openarm_right_joint7"), 6);
    EXPECT_EQ(whole_body_goal::armJointIndex("openarm_left_joint8"), -1);
    EXPECT_EQ(whole_body_goal::armJointIndex("lift_joint"), -1);
    EXPECT_EQ(whole_body_goal::armJointIndex("openarm_left_finger_joint1"), -1);
}

TEST(WholeBodyGoal, MeasureSplitsTheMotion)
{
    const Joints current{{"lift_joint", 0.30}, {"openarm_left_joint2", 0.5}, {"openarm_left_joint4", 1.0}};
    const Joints goal{
        {"lift_joint", 0.10}, {"openarm_left_joint2", -0.5}, {"openarm_left_joint4", 1.5}, {"openarm_left_joint5", 0.2}};
    const Joints rest{{"openarm_left_joint2", 0.0}, {"openarm_left_joint4", 2.0}};
    const auto m = whole_body_goal::measure({0.0, 0.0, 3.0}, {3.0, 4.0, -3.0}, {3.0, 5.0}, current, goal, rest);
    EXPECT_DOUBLE_EQ(m.base_xy, 5.0);
    // The short way round: from 3 rad to -3 rad is 2 pi - 6 rad.
    EXPECT_NEAR(m.base_yaw, 2.0 * M_PI - 6.0, 1e-12);
    // The target lies at pi / 2 from the goal base, which heads -3 rad: the short way round
    // is 3 pi / 2 - 3 rad.
    EXPECT_NEAR(m.facing, 1.5 * M_PI - 3.0, 1e-12);
    EXPECT_NEAR(m.lift, 0.2, 1e-12);
    EXPECT_DOUBLE_EQ(m.arm[1], 1.0);
    EXPECT_DOUBLE_EQ(m.arm[3], 0.5);
    // joint5 has no current value, so it counts as not moved.
    EXPECT_DOUBLE_EQ(m.arm[4], 0.0);
    EXPECT_DOUBLE_EQ(m.armTotal(), 1.5);
    // Only joints with a rest value count: |-0.5 - 0| and |1.5 - 2|.
    EXPECT_DOUBLE_EQ(m.rest[1], 0.5);
    EXPECT_DOUBLE_EQ(m.rest[3], 0.5);
    EXPECT_DOUBLE_EQ(m.rest[4], 0.0);
    EXPECT_DOUBLE_EQ(m.restTotal(), 1.0);
}

// The base x of the next `count` candidates of a search, as the commander takes them when
// each plan fails, until the search runs out.
template <typename Search>
std::vector<double> handOut(Search & search, FakeSolver & solve, std::size_t count)
{
    std::vector<double> xs;
    while (xs.size() < count) {
        const auto candidate = search.next(std::ref(solve));
        if (!candidate) break;
        xs.push_back(candidate->base[0]);
    }
    return xs;
}

whole_body_goal::CandidateSearch searchOver(
    const std::vector<BaseSample> & samples, const Weights & w, std::size_t max_candidates = 8,
    const Joints & rest = kRest)
{
    return whole_body_goal::CandidateSearch(samples, w, kOrigin, kTarget, kCurrent, rest, max_candidates);
}

TEST(WholeBodyGoal, BaseOnlyWeightsTakeTheNearestUsableSampleWithoutExtraIk)
{
    FakeSolver solve{{9.0, 9.0, 0.0, 0.0}, {false, true, true, true}, {}};
    auto s = searchOver(line({0.1, 0.2, 0.3, 0.4}), kBaseOnly);
    EXPECT_EQ(handOut(s, solve, 1), (std::vector<double>{0.2}));
    // The next sample costs 0.3 in base motion alone, more than 0.2, so it is not solved
    // until the plan to 0.2 fails.
    EXPECT_EQ(solve.called, (std::vector<double>{0.1, 0.2}));
    EXPECT_EQ(handOut(s, solve, 1), (std::vector<double>{0.3}));
    EXPECT_EQ(solve.called, (std::vector<double>{0.1, 0.2, 0.3}));
}

TEST(WholeBodyGoal, ArmWeightTradesBaseMotionForArmMotion)
{
    FakeSolver solve{{3.0, 2.0, 0.0, 0.0}, {}, {}};
    Weights w = kBaseOnly;
    w.arm[0] = 0.1;
    auto s = searchOver(line({0.1, 0.2, 0.3, 0.4}), w);
    // Costs: 0.1 + 0.3, 0.2 + 0.2, 0.3 + 0. Sample 0.4 costs 0.4 in the base alone, more
    // than the cheapest 0.3, so the search stops before it.
    const auto first = s.next(std::ref(solve));
    ASSERT_TRUE(first);
    EXPECT_DOUBLE_EQ(first->base[0], 0.3);
    EXPECT_NEAR(first->cost, 0.3, 1e-12);
    EXPECT_EQ(solve.called.size(), 3u);
}

TEST(WholeBodyGoal, RestWeightPrefersTheRestPosture)
{
    FakeSolver solve{{0.0, 1.0}, {}, {}};
    Weights w = kBaseOnly;
    w.rest.fill(1.0);
    auto s = searchOver(line({0.1, 0.2}), w, 8, {{"openarm_left_joint1", 1.0}});
    const auto first = s.next(std::ref(solve));
    ASSERT_TRUE(first);
    EXPECT_DOUBLE_EQ(first->base[0], 0.2);
    EXPECT_DOUBLE_EQ(first->motion.restTotal(), 0.0);
}

TEST(WholeBodyGoal, ZeroRestWeightIgnoresThatJointsRestPosture)
{
    // Sample 0.1 ends joint1 1 rad from rest. With no rest weight on joint1, that costs
    // nothing, and the nearer base pose wins.
    FakeSolver solve{{0.0, 1.0}, {}, {}};
    Weights w = kBaseOnly;
    w.rest.fill(1.0);
    w.rest[0] = 0.0;
    auto s = searchOver(line({0.1, 0.2}), w, 8, {{"openarm_left_joint1", 1.0}});
    const auto first = s.next(std::ref(solve));
    ASSERT_TRUE(first);
    EXPECT_DOUBLE_EQ(first->base[0], 0.1);
    EXPECT_DOUBLE_EQ(first->motion.rest[0], 1.0);
    EXPECT_NEAR(first->cost, 0.1, 1e-12);
}

TEST(WholeBodyGoal, FacingWeightPrefersABasePoseThatFacesTheTarget)
{
    // Sample 0.1 is nearer, but turned 1.5 rad away from the target at (2, 0). Sample 0.2
    // faces it. Each search gets the samples sorted by its own base cost, as
    // sampleBasePoses sorts them.
    const BaseSample turned_away{{0.1, 0.0, 1.5}, 0};
    const BaseSample facing_target{{0.2, 0.0, 0.0}, 0};
    FakeSolver nearest_solve{{0.0, 0.0}, {}, {}};
    auto nearest = searchOver({turned_away, facing_target}, kBaseOnly);
    EXPECT_EQ(handOut(nearest, nearest_solve, 1), (std::vector<double>{0.1}));

    FakeSolver facing_solve{{0.0, 0.0}, {}, {}};
    Weights w = kBaseOnly;
    w.facing = 1.0;
    auto facing = searchOver({facing_target, turned_away}, w);
    const auto first = facing.next(std::ref(facing_solve));
    ASSERT_TRUE(first);
    EXPECT_DOUBLE_EQ(first->base[0], 0.2);
    EXPECT_NEAR(first->motion.facing, 0.0, 1e-12);
    EXPECT_NEAR(first->cost, 0.2, 1e-12);
    // The turned-away sample's base cost alone, 1.6, is above 0.2, so it is not solved
    // until the next candidate is asked for.
    EXPECT_EQ(facing_solve.called, (std::vector<double>{0.2}));
    const auto second = facing.next(std::ref(facing_solve));
    ASSERT_TRUE(second);
    EXPECT_NEAR(second->motion.facing, 1.5, 1e-12);
    EXPECT_NEAR(second->cost, 0.1 + 1.5, 1e-12);
    EXPECT_EQ(facing_solve.called, (std::vector<double>{0.2, 0.1}));
}

TEST(WholeBodyGoal, FailedPlanResumesTheSearchAgainstTheCheapestHeldCandidate)
{
    // Base costs 0.1, 0.2, 0.3 and totals 2.1, 0.2, 0.3. Sample 0.3 is not solved at
    // first, because 0.2 is cheaper than its base cost. When the plan to 0.2 fails, 0.3
    // is still cheaper than the held 2.1 and has to come next.
    FakeSolver solve{{2.0, 0.0, 0.0}, {}, {}};
    Weights w = kBaseOnly;
    w.arm[0] = 1.0;
    auto s = searchOver(line({0.1, 0.2, 0.3}), w);
    EXPECT_EQ(handOut(s, solve, 1), (std::vector<double>{0.2}));
    EXPECT_EQ(solve.called, (std::vector<double>{0.1, 0.2}));
    EXPECT_EQ(handOut(s, solve, 3), (std::vector<double>{0.3, 0.1}));
}

TEST(WholeBodyGoal, HandsOutEveryCandidateOfATierBeforeTheNext)
{
    // Tier 1 holds the cheapest candidate, but tier 0 goes first.
    FakeSolver solve{{5.0, 5.0, 0.0}, {}, {}};
    Weights w = kBaseOnly;
    w.arm[0] = 1.0;
    auto s = searchOver(line({0.1, 0.2, 0.3}, {0, 0, 1}), w);
    EXPECT_EQ(handOut(s, solve, 1), (std::vector<double>{0.1}));
    EXPECT_EQ(solve.called, (std::vector<double>{0.1, 0.2}));
    EXPECT_EQ(handOut(s, solve, 3), (std::vector<double>{0.2, 0.3}));
}

TEST(WholeBodyGoal, HoldsAtMostMaxCandidates)
{
    FakeSolver solve{{9.0, 9.0, 9.0, 0.0}, {}, {}};
    Weights w = kBaseOnly;
    w.arm[0] = 1.0;
    auto s = searchOver(line({0.1, 0.2, 0.3, 0.4}), w, 2);
    // With room for two, the search stops before it reaches the cheap sample 0.4.
    EXPECT_EQ(handOut(s, solve, 1), (std::vector<double>{0.1}));
    EXPECT_EQ(solve.called, (std::vector<double>{0.1, 0.2}));
    EXPECT_EQ(handOut(s, solve, 4), (std::vector<double>{0.2, 0.4, 0.3}));
}

TEST(WholeBodyGoal, EndsWhenNoSampleIsUsable)
{
    FakeSolver solve{{0.0, 0.0}, {false, false}, {}};
    auto s = searchOver(line({0.1, 0.2}), kBaseOnly);
    EXPECT_FALSE(s.next(std::ref(solve)));
    EXPECT_EQ(solve.called, (std::vector<double>{0.1, 0.2}));
    EXPECT_FALSE(s.next(std::ref(solve)));
    EXPECT_EQ(solve.called.size(), 2u);
}

TEST(WholeBodyGoal, PosesOutOfViewGetTheirOwnPlanAttempts)
{
    // Samples 0.1 to 0.4 are in view, 0.5 and 0.6 are not, and each group gets two
    // attempts. After two failed plans in view, the search moves on without solving the
    // other poses in view.
    FakeSolver solve{{0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, {}, {}};
    auto samples = line({0.1, 0.2, 0.3, 0.4, 0.5, 0.6}, {0, 0, 0, 0, 2, 2});
    for (std::size_t i = 0; i < 4; ++i) samples[i].in_view = true;
    whole_body_goal::ViewFirstSearch s(samples, kBaseOnly, kOrigin, kTarget, kCurrent, kRest, 8, 2);
    EXPECT_EQ(handOut(s, solve, 9), (std::vector<double>{0.1, 0.2, 0.5, 0.6}));
    EXPECT_EQ(solve.called, (std::vector<double>{0.1, 0.2, 0.5, 0.6}));
}

TEST(WholeBodyGoal, AFallbackPoseInViewGoesBeforeTheOthersOfItsTier)
{
    // Sample 0.1 is the only pose of the view tiers, and has no IK solution. Of the fallback
    // tier, 0.3 is in view by chance, so it comes before the nearer 0.2, which is not.
    FakeSolver solve{{0.0, 0.0, 0.0, 0.0}, {false, true, true, true}, {}};
    auto samples = line({0.1, 0.2, 0.3, 0.4}, {0, 2, 2, 2});
    samples[0].in_view = true;
    samples[2].in_view = true;
    whole_body_goal::ViewFirstSearch s(samples, kBaseOnly, kOrigin, kTarget, kCurrent, kRest, 8, 2);
    EXPECT_EQ(handOut(s, solve, 9), (std::vector<double>{0.3, 0.2, 0.4}));
    EXPECT_EQ(solve.called, (std::vector<double>{0.1, 0.3, 0.2, 0.4}));
}

TEST(WholeBodyGoal, WithoutPosesInViewTheAttemptsAreOneGroup)
{
    FakeSolver solve{{0.0, 0.0, 0.0}, {}, {}};
    whole_body_goal::ViewFirstSearch s(line({0.1, 0.2, 0.3}), kBaseOnly, kOrigin, kTarget, kCurrent, kRest, 8, 2);
    EXPECT_EQ(handOut(s, solve, 9), (std::vector<double>{0.1, 0.2}));
}

TEST(WholeBodyGoal, SamplesAreSortedByBaseCostWithinEachTier)
{
    std::mt19937 rng(3);
    Weights w = kBaseOnly;
    w.base_yaw = 0.5;
    w.facing = 0.3;
    const BasePose from{0.2, -0.1, 0.4};
    const Position target{1.5, 0.0};
    const auto samples = whole_body_goal::sampleBasePoses(target[0], target[1], 1.0, 0.0, from, 0.05, 0.2, w, rng);
    ASSERT_EQ(samples.size(), 80u);
    for (std::size_t i = 0; i < samples.size(); ++i) {
        EXPECT_EQ(samples[i].tier, i < 40 ? 0 : 1);
        if (i > 0 && samples[i].tier == samples[i - 1].tier) {
            EXPECT_LE(
                whole_body_goal::baseCost(w, from, samples[i - 1].pose, target),
                whole_body_goal::baseCost(w, from, samples[i].pose, target));
        }
    }
}

// The head camera and the shoulders of the robot model, in base_footprint.
constexpr Position kCamera{0.275, 0.06};
constexpr double kShoulderX = 0.16;
constexpr double kLeftShoulderY = 0.092;

TEST(WholeBodyGoal, AViewLimitPutsPosesInViewFirstAndKeepsTheOthers)
{
    Weights w = kBaseOnly;
    w.facing = 0.5;
    const Position target{1.5, 0.0};
    for (const double shoulder_y : {kLeftShoulderY, -kLeftShoulderY}) {
        std::mt19937 rng(3);
        const whole_body_goal::ViewLimit view{kCamera, 0.61};
        const auto samples = whole_body_goal::sampleBasePoses(
            target[0], target[1], 1.0, 0.0, kOrigin, kShoulderX, shoulder_y, w, rng, view);
        ASSERT_EQ(samples.size(), 160u);
        int outside_in_fallback = 0;
        int inside_in_fallback = 0;
        for (std::size_t i = 0; i < samples.size(); ++i) {
            // Four tiers of 40, in order: two in view, then the two of a goal without a limit.
            const int tier = samples[i].tier;
            EXPECT_EQ(tier, samples[i / 40 * 40].tier);
            if (i >= 40 && i % 40 == 0) {
                EXPECT_GT(tier, samples[i - 1].tier);
            }
            const bool view_tier = i < 80;
            const double angle = whole_body_goal::viewAngle(samples[i].pose, kCamera, target);
            // A fallback pose in view by chance is in view too, so it is solved with the others in view.
            EXPECT_EQ(samples[i].in_view, angle <= view.max_angle);
            if (view_tier) {
                EXPECT_LE(angle, view.max_angle);
            } else if (angle > view.max_angle) {
                ++outside_in_fallback;
            } else {
                ++inside_in_fallback;
            }
            if (i > 0 && tier == samples[i - 1].tier) {
                EXPECT_LE(
                    whole_body_goal::baseCost(w, kOrigin, samples[i - 1].pose, target),
                    whole_body_goal::baseCost(w, kOrigin, samples[i].pose, target));
            }
        }
        // The fallback tiers are the ones without the limit, which mostly face away.
        EXPECT_GT(outside_in_fallback, 40);
        EXPECT_GT(inside_in_fallback, 0);
    }
}

TEST(WholeBodyGoal, AViewLimitNoPoseMeetsLeavesOnlyTheFallbackTiers)
{
    // A camera 5 m to the left of the base centre looks along a line 5 m from a target
    // the arm reaches, so no pose has the target within 0.1 rad of its axis.
    std::mt19937 rng(3);
    const whole_body_goal::ViewLimit view{{0.0, 5.0}, 0.1};
    const auto samples = whole_body_goal::sampleBasePoses(
        1.5, 0.0, 1.0, 0.0, kOrigin, kShoulderX, kLeftShoulderY, kBaseOnly, rng, view);
    ASSERT_EQ(samples.size(), 80u);
    for (std::size_t i = 0; i < samples.size(); ++i) {
        EXPECT_EQ(samples[i].tier, samples[i < 40 ? 0 : 40].tier);
        EXPECT_FALSE(samples[i].in_view);
    }
    EXPECT_LT(samples[0].tier, samples[40].tier);
}

TEST(WholeBodyGoal, ViewAngleIsMeasuredFromTheCamera)
{
    // Straight ahead of the base centre, but 0.1 m to the right of a camera on the left.
    EXPECT_NEAR(whole_body_goal::viewAngle({0.0, 0.0, 0.0}, {0.0, 0.1}, {1.0, 0.0}), std::atan2(0.1, 1.0), 1e-9);
    EXPECT_NEAR(whole_body_goal::facingError({0.0, 0.0, 0.0}, {1.0, 0.0}), 0.0, 1e-9);
    // Turned a quarter left at (1, 1), the camera 0.1 m ahead sits at (1, 1.1), and a
    // target at (0, 1.1) is a quarter turn to its left.
    EXPECT_NEAR(whole_body_goal::viewAngle({1.0, 1.0, M_PI / 2}, {0.1, 0.0}, {0.0, 1.1}), M_PI / 2, 1e-9);
    // Across the seam: heading 3 rad, the target at -3 rad, 2 pi - 6 rad the short way round.
    EXPECT_NEAR(
        whole_body_goal::viewAngle({0.0, 0.0, 3.0}, {0.0, 0.0}, {std::cos(-3.0), std::sin(-3.0)}),
        2.0 * M_PI - 6.0, 1e-9);
    // Straight behind.
    EXPECT_NEAR(whole_body_goal::viewAngle({0.0, 0.0, 0.0}, {0.0, 0.0}, {-1.0, 0.0}), M_PI, 1e-9);
}

TEST(WholeBodyGoal, HeadsTowardATargetOnlyWhenItIsAwayFromTheBase)
{
    // The bearing from the base, whatever the base's own heading.
    const auto behind = whole_body_goal::headingToward({1.0, 1.0, 0.5}, {0.0, 1.0});
    ASSERT_TRUE(behind.has_value());
    EXPECT_NEAR(std::abs(*behind), M_PI, 1e-9);
    const auto ahead = whole_body_goal::headingToward({0.0, 0.0, -2.0}, {1.0, 1.0});
    ASSERT_TRUE(ahead.has_value());
    EXPECT_NEAR(*ahead, M_PI / 4, 1e-9);
    // Over the base the bearing says nothing, and the heading is left alone.
    EXPECT_FALSE(whole_body_goal::headingToward({1.0, 1.0, 0.5}, {1.0, 1.0}).has_value());
    EXPECT_FALSE(
        whole_body_goal::headingToward({0.0, 0.0, 0.0}, {whole_body_goal::kMinBearingDistance - 0.01, 0.0})
            .has_value());
}

TEST(WholeBodyGoal, WeightsDoNotChangeWhichBasePosesAreSampled)
{
    std::mt19937 rng_a(7);
    std::mt19937 rng_b(7);
    Weights heavy_yaw;
    heavy_yaw.base_yaw = 5.0;
    auto a = whole_body_goal::sampleBasePoses(1.5, 0.3, 0.0, 0.0, kOrigin, 0.0, 0.2, Weights{}, rng_a);
    auto b = whole_body_goal::sampleBasePoses(1.5, 0.3, 0.0, 0.0, kOrigin, 0.0, 0.2, heavy_yaw, rng_b);
    const auto key = [](const BaseSample & s) { return std::make_tuple(s.tier, s.pose[0], s.pose[1], s.pose[2]); };
    std::vector<std::tuple<int, double, double, double>> ka, kb;
    for (const auto & s : a) ka.push_back(key(s));
    for (const auto & s : b) kb.push_back(key(s));
    std::sort(ka.begin(), ka.end());
    std::sort(kb.begin(), kb.end());
    EXPECT_EQ(ka, kb);
}

TEST(WholeBodyGoal, HoldsTheLiftFirstOnlyForAGoalNearTheHandsHeight)
{
    // Turning the hand in place, and small moves up or down, keep the lift.
    EXPECT_TRUE(whole_body_goal::holdLiftFirst(0.80, 0.80));
    EXPECT_TRUE(whole_body_goal::holdLiftFirst(0.84, 0.80));
    EXPECT_TRUE(whole_body_goal::holdLiftFirst(0.76, 0.80));
    // Just past the 0.05 m band, up or down, the lift goes free first.
    EXPECT_FALSE(whole_body_goal::holdLiftFirst(0.86, 0.80));
    EXPECT_FALSE(whole_body_goal::holdLiftFirst(0.74, 0.80));
    // The Chula side grasp: a pre-grasp at 0.862 m from the hand's home height, 0.468 m.
    EXPECT_FALSE(whole_body_goal::holdLiftFirst(0.862, 0.468));
    EXPECT_FALSE(whole_body_goal::holdLiftFirst(0.468, 0.862));
    EXPECT_FALSE(whole_body_goal::holdLiftFirst(0.80, std::nullopt));
}

}  // namespace
