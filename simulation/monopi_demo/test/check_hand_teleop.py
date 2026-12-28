"""End-to-end check against a freshly started demo (it moves the robot and assumes its start pose): exercise hand_teleop like a user in RViz: drags (POSE_UPDATE..MOUSE_UP), menus (MENU_SELECT).
Checks the preview (Hand goal) and the result (hand tool points vs targets, untouched joints)."""
import math, time, rclpy
from geometry_msgs.msg import Pose, Quaternion
from moveit_msgs.msg import DisplayRobotState
from sensor_msgs.msg import JointState
from visualization_msgs.msg import InteractiveMarkerFeedback as FB, Marker, MarkerArray
from visualization_msgs.srv import GetInteractiveMarkers
from tf2_ros import Buffer, TransformListener
rclpy.init(); n = rclpy.create_node("tt3"); js = {}; prev = {}; status = {}
n.create_subscription(JointState, "/joint_states", lambda m: js.update(zip(m.name, m.position)), 10)
n.create_subscription(DisplayRobotState, "/hand_teleop/goal_state", lambda m: prev.update(s=m), 10)
n.create_subscription(MarkerArray, "/hand_teleop/status", lambda m: status.update(s=m), 10)
pub = n.create_publisher(FB, "/hand_teleop/feedback", 10)
tf = Buffer(); TransformListener(tf, n)
cli = n.create_client(GetInteractiveMarkers, "/hand_teleop/get_interactive_markers")
PLAN, PLAN_ONLY, EXECUTE, RESET, ARM_LIFT, WHOLE = 1, 2, 3, 4, 5, 6      # menu order
def spin(s):
    t0 = time.time()
    while time.time() - t0 < s: rclpy.spin_once(n, timeout_sec=0.05)
def markers():
    f = cli.call_async(GetInteractiveMarkers.Request()); rclpy.spin_until_future_complete(n, f, timeout_sec=10)
    return {m.name: m.pose for m in f.result().markers}
def base():
    t = tf.lookup_transform("map", "base_footprint", rclpy.time.Time()).transform; q = t.rotation
    return (t.translation.x, t.translation.y, math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z)))
def send(name, ev, pose=None, menu=0):
    m = FB(client_id="t", marker_name=name, event_type=ev, menu_entry_id=menu); m.header.frame_id = "map"
    if pose: m.pose = pose
    pub.publish(m); spin(0.3)
def arm(side): return [js[f"openarm_{side}_joint{i}"] for i in range(1, 8)]
def preview_arm(side):
    s = prev["s"].state.joint_state; d = dict(zip(s.name, s.position)); return [d[f"openarm_{side}_joint{i}"] for i in range(1, 8)]
def colour():
    c = prev["s"].highlight_links[0].color
    return "green" if c.g > 0.8 else ("orange" if c.r > 0.9 and c.g > 0.4 else "red")
def green(): return colour() == "green"
def drag(name, dx=0.0, dy=0.0, dz=0.0, dyaw=0.0):
    p0 = markers()[name]; tgt = None
    for k in range(1, 6):
        q = Pose(); q.position.x = p0.position.x + dx*k/5; q.position.y = p0.position.y + dy*k/5; q.position.z = p0.position.z + dz*k/5
        if name == "base":
            yaw = math.atan2(2*p0.orientation.w*p0.orientation.z, 1-2*p0.orientation.z**2) + dyaw*k/5
            q.orientation = Quaternion(z=math.sin(yaw/2), w=math.cos(yaw/2))
        else:
            q.orientation = p0.orientation
        send(name, FB.POSE_UPDATE if k < 5 else FB.MOUSE_UP, q); tgt = q
    spin(0.5); return tgt
def dist(a, b): return math.dist((a.position.x, a.position.y, a.position.z), (b.position.x, b.position.y, b.position.z))
def maxdiff(a, b): return max(abs(x - y) for x, y in zip(a, b))
def settled():
    """Positions of the joints and the base, to see whether the robot moves."""
    return arm("left") + arm("right") + [js["lift_joint"]] + list(base())
def execute(wait=45):
    """Plan & Execute, then wait until the robot has moved and stood still for 3 s (at most `wait` s)."""
    send("right_hand", FB.MENU_SELECT, menu=PLAN)
    t0 = time.time(); last, still, moved = settled(), time.time(), False
    while time.time() - t0 < wait:
        spin(0.5); now = settled()
        if maxdiff(now, last) > 0.002: last, still, moved = now, time.time(), True
        if time.time() - still > (3.0 if moved else 12.0): break
ok_all = True
def check(label, cond):
    global ok_all; ok_all &= bool(cond); print(f"  [{'PASS' if cond else 'FAIL'}] {label}")
spin(2.0)

print("A) drag right hand up 15 cm, then left hand forward 10 / up 10, no execute in between; then one Plan & Execute")
send("right_hand", FB.MENU_SELECT, menu=RESET); spin(1)
left0, right0 = arm("left"), arm("right")
tr = drag("right_hand", dz=0.15); pr_r = preview_arm("right")
check("preview after the right drag: right arm changed", maxdiff(pr_r, right0) > 0.01)
tl = drag("left_hand", dx=0.10, dz=0.10); pr_r2, pr_l2 = preview_arm("right"), preview_arm("left")
check("preview after the left drag: right arm KEPT its goal", maxdiff(pr_r2, right0) > 0.01 and green())
check("preview after the left drag: left arm changed", maxdiff(pr_l2, left0) > 0.01)
execute()
m = markers()
check(f"right hand at its target ({dist(m['right_hand'], tr)*100:.1f} cm)", dist(m["right_hand"], tr) < 0.03)
check(f"left hand at its target ({dist(m['left_hand'], tl)*100:.1f} cm)", dist(m["left_hand"], tl) < 0.03)

print("B) right hand, execute; then left hand into the base (must be refused), then left hand forward, execute")
tr = drag("right_hand", dx=0.08, dz=-0.05); execute()
right1, left1 = arm("right"), arm("left")
drag("left_hand", dz=-0.08)
check(f"colliding left goal previewed orange (got {colour()})", colour() == "orange")
execute(5)
check(f"colliding goal not executed (left arm moved {maxdiff(arm('left'), left1):.3f} rad)", maxdiff(arm("left"), left1) < 0.02)
send("right_hand", FB.MENU_SELECT, menu=RESET); spin(1)
tl = drag("left_hand", dx=0.08, dz=0.05); check("reachable left goal previewed green", green()); execute()
check(f"right arm joints unchanged by the left motion (max {maxdiff(arm('right'), right1):.3f} rad)", maxdiff(arm("right"), right1) < 0.02)
m = markers()
check(f"left hand at its target ({dist(m['left_hand'], tl)*100:.1f} cm)", dist(m["left_hand"], tl) < 0.03)

print("C) base 20 cm back and turned 0.2 rad, plus right hand up 10 cm, one Plan & Execute")
b0 = base(); left1 = arm("left")
tb = drag("base", dx=-0.20, dyaw=0.2); tr = drag("right_hand", dz=0.10)
check("preview green", green())
execute(60)
b1 = base()
check(f"base moved to its marker ({b1[0]-b0[0]:+.3f} m, {b1[2]-b0[2]:+.3f} rad)", abs(b1[0]-b0[0]+0.20) < 0.02 and abs(b1[2]-b0[2]-0.2) < 0.03)
m = markers()
check(f"right hand at its target ({dist(m['right_hand'], tr)*100:.1f} cm)", dist(m["right_hand"], tr) < 0.03)
check(f"left arm joints unchanged (max {maxdiff(arm('left'), left1):.3f} rad)", maxdiff(arm("left"), left1) < 0.02)

print("D) whole-body mode: right hand 45 cm to the right")
send("right_hand", FB.MENU_SELECT, menu=WHOLE); b0 = base()
tr = drag("right_hand", dy=-0.45); check("preview green", green()); execute(60)
m = markers(); b1 = base()
check(f"right hand at its target ({dist(m['right_hand'], tr)*100:.1f} cm), base moved {math.dist(b0[:2], b1[:2]):.2f} m", dist(m["right_hand"], tr) < 0.03)
send("right_hand", FB.MENU_SELECT, menu=ARM_LIFT)
print("E) turning the right hand (IK cascade, red text above the marker)")
def quat_mul(a, b):
    return Quaternion(w=a.w*b.w-a.x*b.x-a.y*b.y-a.z*b.z, x=a.w*b.x+a.x*b.w+a.y*b.z-a.z*b.y,
                      y=a.w*b.y-a.x*b.z+a.y*b.w+a.z*b.x, z=a.w*b.z+a.x*b.y-a.y*b.x+a.z*b.w)
def angle(a, b): return math.degrees(2*math.acos(min(1.0, abs(a.w*b.w+a.x*b.x+a.y*b.y+a.z*b.z))))
def turn(name, axis, deg):
    """Ring drag: about the gripper's own axis, from where the marker is now."""
    p0 = markers()[name]
    for k in range(1, 6):
        h = math.radians(deg*k/5)/2
        q = Pose(position=p0.position, orientation=quat_mul(p0.orientation, Quaternion(w=math.cos(h), **{axis: math.sin(h)})))
        send(name, FB.POSE_UPDATE if k < 5 else FB.MOUSE_UP, q)
    spin(1.5); return q
def text(side="right"):
    m = [m for m in status.get("s").markers if m.id == ("right", "left").index(side)][0]
    return m.text if m.action == Marker.ADD else ""
def reset(): send("right_hand", FB.MENU_SELECT, menu=RESET); spin(1.5)
def lift_hand():
    drag("right_hand", dx=0.05, dz=0.10); execute(); reset()
send("right_hand", FB.MENU_SELECT, menu=ARM_LIFT); reset(); lift_hand()
seen = []
for axis, deg in (("z", 60), ("z", -60), ("y", 45), ("y", 85), ("x", 60), ("x", -45), ("y", -90), ("x", -90)):
    reset(); turn("right_hand", axis, deg); c, t = colour(), text(); seen.append((axis, deg, c))
    print(f"     own {axis} {deg:+d} deg: {c}" + (" | " + t.replace(chr(10), ", ") if t else ""))
    check("text shown exactly when red", bool(t) == (c == "red"))
    if c == "red": check("text names a joint at its limit", "at its limit" in t)
check("turning about the pointing axis reaches", all(c != "red" for a, d, c in seen if a == "z"))
check("a tilt past the wrist's range is red", any(c == "red" for a, d, c in seen if a != "z"))
reset(); r0 = arm("right"); turn("right_hand", "y", -90); execute(4)
check("red goal not executed", maxdiff(arm("right"), r0) < 0.02)
send("right_hand", FB.MENU_SELECT, menu=WHOLE); spin(2)
check(f"whole body reaches the same goal ({colour()}), text gone", colour() != "red" and not text())
send("right_hand", FB.MENU_SELECT, menu=ARM_LIFT); reset(); drag("base", dx=-0.02); turn("right_hand", "y", -90)
check("red with a dragged base: the text says the base is held", "base is held" in text())
reset(); check("Reset removes the text", not text())
tr = turn("right_hand", "y", 45)
check(f"45 deg tilt previewed green (got {colour()})", green()); execute(); m = markers()["right_hand"]
check(f"hand at the tilted target ({dist(m, tr)*100:.1f} cm, {angle(m.orientation, tr.orientation):.1f} deg)",
      dist(m, tr) < 0.03 and angle(m.orientation, tr.orientation) < 4)
print("F) Plan only, then Execute plan")
reset(); r0 = settled(); tr = drag("right_hand", dz=-0.06); send("right_hand", FB.MENU_SELECT, menu=PLAN_ONLY); spin(4)
check(f"Plan only does not move the robot ({maxdiff(settled(), r0):.4f})", maxdiff(settled(), r0) < 0.005)
send("right_hand", FB.MENU_SELECT, menu=EXECUTE); spin(12); m = markers()["right_hand"]
check(f"Execute plan reaches the target ({dist(m, tr)*100:.1f} cm)", dist(m, tr) < 0.03)
r0 = settled(); drag("right_hand", dz=0.05); send("right_hand", FB.MENU_SELECT, menu=PLAN_ONLY); spin(3)
drag("right_hand", dz=0.02); send("right_hand", FB.MENU_SELECT, menu=EXECUTE); spin(3)
check("a plan for an older goal is not executed", maxdiff(settled(), r0) < 0.005)
print("ALL PASS" if ok_all else "SOME FAILED")
