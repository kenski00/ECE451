import rclpy
from rclpy.node import Node
# Imported CompressedImage instead of Image
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from rclpy.action import ActionClient
from control_msgs.action import GripperCommand
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan, CompressedImage
from geometry_msgs.msg import Twist
from cv_bridge import CvBridge, CvBridgeError
import cv2
import numpy as np
import math
import time

STOP_DISTANCE    = 0.3   # meters — stop when LiDAR reads this close
FORWARD_SPEED    = 0.1   # m/s
SEARCH_SPIN_SPEED = 0.3  # rad/s
TURN_KP          = 0.002 # proportional steering gain

BASE_X = -0.080
BASE_Z =  0.118
L2     = 0.059
L3     = np.sqrt(0.024**2 + 0.128**2)
L45    = 0.124 + 0.082
ALPHA3 = np.arctan2(0.024, 0.128)


def forward_kinematics(j1, j2, j3, j4):
    x = BASE_X + (L2  * np.cos(j2) +
                  L3  * np.cos(j2 + j3 + ALPHA3) +
                  L45 * np.cos(j2 + j3 + j4))
    z = BASE_Z + (L2  * np.sin(j2) +
                  L3  * np.sin(j2 + j3 + ALPHA3) +
                  L45 * np.sin(j2 + j3 + j4))
    return x, z

def linear_path_down_simple(start_joints, steps=10):
    j1, j2, j3, j4 = start_joints
    waypoints = []
    delta_j2 = +0.057  # positive j2 = down in this robot
    x0, z0 = forward_kinematics(j1, j2, j3, j4)

    for i in range(1, steps + 1):
        new_j2 = j2 + delta_j2 * i
        new_j3 = j3
        new_j4 = -(new_j2 + new_j3)
        waypoints.append([j1, new_j2, new_j3, new_j4])
        x, z = forward_kinematics(j1, new_j2, new_j3, new_j4)
        print(f"    Waypoint {i:2d}: joints=[0.000, {new_j2:.3f}, {new_j3:.3f}, {new_j4:.3f}]  x={x:.4f}, z={z:.4f}  (dz={z-z0:+.4f})")

    x_end, z_end = forward_kinematics(*waypoints[-1])
    print(f"    Total drop: {z_end - z0:+.4f}m  (target: -0.1000m)")
    return waypoints


class OMxTrajectoryPublisher(Node):
    def __init__(self):
        super().__init__('omx_trajectory_publisher')
        self.publisher_ = self.create_publisher(
            JointTrajectory,
            '/arm_controller/joint_trajectory',
            10
        )
        self.joint_names = ['joint1', 'joint2', 'joint3', 'joint4']

    def send_trajectory(self, positions_list, duration=2.0):
        traj_msg = JointTrajectory()
        traj_msg.joint_names = self.joint_names
        time_from_start = 0.0
        for pos in positions_list:
            point = JointTrajectoryPoint()
            point.positions = pos
            time_from_start += duration
            point.velocities = []
            point.accelerations = []
            point.effort = []
            point.time_from_start.sec = int(time_from_start)
            point.time_from_start.nanosec = int((time_from_start % 1) * 1e9)
            traj_msg.points.append(point)
        self.get_logger().info(f"Publishing trajectory with {len(positions_list)} points...")
        self.publisher_.publish(traj_msg)


class GripperController(Node):
    def __init__(self):
        super().__init__('gripper_controller_client')
        self._client = ActionClient(self, GripperCommand, '/gripper_controller/gripper_cmd')

    def send_gripper_command(self, position: float, max_effort: float = 0.0):
        if not self._client.wait_for_server(timeout_sec=5.0):
            self.get_logger().error('Gripper action server not available!')
            return
        goal_msg = GripperCommand.Goal()
        goal_msg.command.position = position
        goal_msg.command.max_effort = max_effort
        self.get_logger().info(f'Sending gripper command: position={position:.4f} m')
        send_goal_future = self._client.send_goal_async(goal_msg)
        send_goal_future.add_done_callback(self.goal_response_callback)

    def goal_response_callback(self, future):
        goal_handle = future.result()
        if not goal_handle.accepted:
            self.get_logger().warn('Gripper command rejected.')
            return
        result_future = goal_handle.get_result_async()
        result_future.add_done_callback(self.result_callback)

    def result_callback(self, future):
        result = future.result().result
        self.get_logger().info(f'Gripper action completed. Position reached: {result.position:.4f} m')


class RedBallTracker(Node):
    def __init__(self):
        super().__init__('red_ball_tracker')

        # Subscribing to CompressedImage on the compressed topic
        self.subscription = self.create_subscription(
            CompressedImage, '/camera/image_raw/compressed', self.image_callback, 10)
        
        self.scan_sub = self.create_subscription(
            LaserScan, '/scan', self.scan_callback, 10)
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.bridge = CvBridge()

        self.ball_x      = None   # pixel x of detected ball
        self.ball_radius = None   # pixel radius of detected ball
        self.min_distance = float('inf')  # closest LiDAR reading (meters)
        self.stopped     = False

        self.get_logger().info("Red Ball Tracker started (Using Compressed Video Feed).")

    def scan_callback(self, msg):
        # Get the closest valid LiDAR reading in front of the robot
        # Front = indices near 0 and 359 (±30 degrees)
        ranges = np.array(msg.ranges)
        ranges[ranges == 0.0] = float('inf')  # filter invalid readings

        # Take front 60 degree arc (±30 degrees)
        front = np.concatenate([ranges[:30], ranges[-30:]])
        valid = front[np.isfinite(front)]

        if len(valid) > 0:
            self.min_distance = float(np.min(valid))

    def image_callback(self, msg):
        if self.stopped:
            return

        try:
            # Use compressed_imgmsg_to_cv2 to decode the jpeg/png stream
            frame = self.bridge.compressed_imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except CvBridgeError as e:
            self.get_logger().error(f"CV Bridge error: {e}")
            return

        height, width, _ = frame.shape
        image_center_x = width / 2

        # ── Red detection ──────────────────────────────────────────────────
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = (cv2.inRange(hsv, np.array([0,   120,  70]), np.array([10,  255, 255])) |
                cv2.inRange(hsv, np.array([170, 120,  70]), np.array([180, 255, 255])))
        mask = cv2.GaussianBlur(mask, (9, 9), 2)

        circles = cv2.HoughCircles(
            mask, cv2.HOUGH_GRADIENT, dp=1.2, minDist=50,
            param1=100, param2=20, minRadius=5, maxRadius=300
        )

        twist = Twist()

        # ── Check LiDAR stop condition ─────────────────────────────────────
        if self.min_distance <= STOP_DISTANCE:
            twist.linear.x  = 0.0
            twist.angular.z = 0.0
            self.cmd_pub.publish(twist)
            self.stopped = True
            pickupBall()
            self.get_logger().info(
                f"Stopped! LiDAR distance={self.min_distance:.3f}m "
                f"(target: {STOP_DISTANCE}m)")
            return

        # ── Movement logic ─────────────────────────────────────────────────
        if circles is not None:
            circles = np.uint16(np.around(circles))
            largest = max(circles[0, :], key=lambda c: c[2])
            x, y, r = largest

            cv2.circle(frame, (x, y), r, (0, 255, 0), 2)
            cv2.circle(frame, (x, y), 2, (0, 0, 255), 3)

            error_x = image_center_x - x
            twist.linear.x  = FORWARD_SPEED
            twist.angular.z = float(error_x * TURN_KP)
            self.get_logger().info(
                f"Approaching... LiDAR={self.min_distance:.2f}m, "
                f"ball_x={x}, r={r}")
        else:
            # No ball — spin to search
            twist.linear.x  = 0.0
            twist.angular.z = SEARCH_SPIN_SPEED
            self.get_logger().debug("Searching for ball...")

        self.cmd_pub.publish(twist)

        cv2.imshow("Robot View", frame)
        cv2.waitKey(1)


def pickupBall(args=None):

    #rclpy.init(args=args)
    trajectory_node = OMxTrajectoryPublisher()
    gripper_node = GripperController()
    try:
        print("\n========================================")
        print("  OpenManipulator-X Homework 7 Routine")
        print("========================================")

        # ── Ready position ──────────────────────────────────────────────────
        j2_ready, j3_ready = 0.5, -0.5
        j4_ready = -(j2_ready + j3_ready)
        x_ready, z_ready = forward_kinematics(0, j2_ready, j3_ready, j4_ready)
        print(f"\n[READY POSITION]")
        print(f"  joints = [0.000, {j2_ready:.3f}, {j3_ready:.3f}, {j4_ready:.3f}]")
        print(f"  x={x_ready:.4f}, z={z_ready:.4f}")

        # ── Step (a): wrist UP 0.05m ────────────────────────────────────────
        j2_a = j2_ready - 0.130   # negative j2 = up
        j3_a = j3_ready
        j4_a = j4_ready           # orientation doesn't matter
        x_a, z_a = forward_kinematics(0, j2_a, j3_a, j4_a)
        print(f"\n[STEP A] Wrist UP 0.05m")
        print(f"  joints = [0.000, {j2_a:.3f}, {j3_a:.3f}, {j4_a:.3f}]")
        print(f"  x={x_a:.4f}, z={z_a:.4f}  (dz={z_a - z_ready:+.4f}, target: +0.0500)")

        # ── Step (b): level gripper ─────────────────────────────────────────
        j2_b = j2_a
        j3_b = j3_a
        j4_b = -(j2_b + j3_b)
        x_b, z_b = forward_kinematics(0, j2_b, j3_b, j4_b)
        print(f"\n[STEP B] Level Gripper")
        print(f"  joints = [0.000, {j2_b:.3f}, {j3_b:.3f}, {j4_b:.3f}]")
        print(f"  x={x_b:.4f}, z={z_b:.4f}")
        print(f"  j2+j3+j4 = {j2_b+j3_b+j4_b:.6f}  (target: 0.000000)")

        # ── Send setup: home → ready → (a) → (b) ───────────────────────────
        setup = [
            [0.0, 0.0,      0.0,      0.0     ],  # Home
            [0.0, j2_ready, j3_ready, j4_ready],  # Ready
            [0.0, j2_a,     j3_a,     j4_a    ],  # (a) up
            [0.0, j2_b,     j3_b,     j4_b    ],  # (b) level
        ]
        print(f"\n[SENDING SETUP TRAJECTORY]")
        print(f"  [0] Home:   [0.000,  0.000,  0.000,  0.000]")
        print(f"  [1] Ready:  [0.000, {j2_ready:.3f}, {j3_ready:.3f}, {j4_ready:.3f}]")
        print(f"  [2] Step a: [0.000, {j2_a:.3f}, {j3_a:.3f}, {j4_a:.3f}]")
        print(f"  [3] Step b: [0.000, {j2_b:.3f}, {j3_b:.3f}, {j4_b:.3f}]")
        trajectory_node.send_trajectory(setup, duration=2.0)
        wait = len(setup) * 2.0 + 1.0
        print(f"  Waiting {wait}s...")
        time.sleep(wait)

        # ── Step (c): open gripper ──────────────────────────────────────────
        print(f"\n[STEP C] Opening Gripper")
        print(f"  Sending position=0.0250m (fully open)")
        gripper_node.send_gripper_command(position=0.025)
        rclpy.spin_once(gripper_node, timeout_sec=2.0)
        time.sleep(2.0)
        print(f"  Done")

        # ── Step (d): wrist DOWN 0.1m ───────────────────────────────────────
        print(f"\n[STEP D] Wrist DOWN 0.1m (linear path, gripper level)")
        level_pose = [0.0, j2_b, j3_b, j4_b]
        down_waypoints = linear_path_down_simple(level_pose, steps=10)
        trajectory_node.send_trajectory(down_waypoints, duration=0.5)
        wait = len(down_waypoints) * 0.5 + 1.0
        print(f"  Waiting {wait}s...")
        time.sleep(wait)

        # ── Step (e): close gripper ─────────────────────────────────────────
        print(f"\n[STEP E] Closing Gripper")
        print(f"  Sending position=-0.0150m (fully closed)")
        gripper_node.send_gripper_command(position=-0.015)
        rclpy.spin_once(gripper_node, timeout_sec=2.0)
        time.sleep(2.0)
        print(f"  Done")

        print("\n========================================")
        print("         Routine Complete!")
        print("========================================\n")

    except KeyboardInterrupt:
        pass
    finally:
        trajectory_node.destroy_node()
        gripper_node.destroy_node()
        rclpy.shutdown()



    

def main(args=None):
    rclpy.init(args=args)
    node = RedBallTracker()
    try:
        # Keep spinning until stopped flag is set
        while rclpy.ok() and not node.stopped:
            rclpy.spin_once(node, timeout_sec=0.05)

        # Once stopped, publish zero and exit cleanly
        node.get_logger().info("Goal reached — shutting down.")
        node.cmd_pub.publish(Twist())

    except KeyboardInterrupt:
        pass
    finally:
        node.cmd_pub.publish(Twist())
        node.destroy_node()
        rclpy.shutdown()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
