import rclpy, numpy as np, cv2, mediapipe as mp
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo
from std_msgs.msg import Float32
from geometry_msgs.msg import PoseStamped
from cv_bridge import CvBridge

LAND = {"L":61, "R":291, "UP":13, "DN":14}

def quat_from_axes(x, y, z):
    R = np.column_stack([x, y, z])
    u, _, vT = np.linalg.svd(R)
    R = u @ vT
    qw = np.sqrt(max(0.0, 1.0 + np.trace(R))) / 2.0
    if qw < 1e-6:
        return 0.0, 0.0, 0.0, 1.0
    qx = (R[2, 1] - R[1, 2]) / (4 * qw)
    qy = (R[0, 2] - R[2, 0]) / (4 * qw)
    qz = (R[1, 0] - R[0, 1]) / (4 * qw)
    return qx, qy, qz, qw

class MouthTracker(Node):
    def __init__(self):
        super().__init__("mouth_tracker")
        self.declare_parameter("rgb_topic", "/camera/color/image_raw")
        self.declare_parameter("depth_topic", "/camera/aligned_depth_to_color/image_raw")
        self.declare_parameter("camera_info_topic", "/camera/color/camera_info")
        self.declare_parameter("use_depth", True)
        self.declare_parameter("assumed_mouth_width_mm", 50.0)
        self.declare_parameter("ema_alpha", 0.5)
        self.declare_parameter("depth_patch", 7)
        self.declare_parameter("frame_id", "camera_color_optical_frame")

        self.bridge = CvBridge()
        self.fx = self.fy = self.cx = self.cy = None
        self.depth_img = None
        self.use_depth = self.get_parameter("use_depth").get_parameter_value().bool_value

        self.sub_cam = self.create_subscription(
            Image,
            self.get_parameter("rgb_topic").get_parameter_value().string_value,
            self.on_image,
            10,
        )
        if self.use_depth:
            self.sub_depth = self.create_subscription(
                Image,
                self.get_parameter("depth_topic").get_parameter_value().string_value,
                self.on_depth,
                10,
            )
        self.sub_info = self.create_subscription(
            CameraInfo,
            self.get_parameter("camera_info_topic").get_parameter_value().string_value,
            self.on_info,
            10,
        )

        self.pub_pose = self.create_publisher(PoseStamped, "mouth_tracker/pose", 10)
        self.pub_apert = self.create_publisher(Float32, "mouth_tracker/aperture", 10)
        self.pub_dbg = self.create_publisher(Image, "mouth_tracker/debug_image", 1)

        self.face = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.ema_alpha = float(self.get_parameter("ema_alpha").value)
        self.state_pos = None

    def on_info(self, msg: CameraInfo):
        self.fx, self.fy = msg.k[0], msg.k[4]
        self.cx, self.cy = msg.k[2], msg.k[5]

    def on_depth(self, msg: Image):
        self.depth_img = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")

    def backproject(self, u, v, depth_m):
        x = (u - self.cx) / self.fx * depth_m
        y = (v - self.cy) / self.fy * depth_m
        z = depth_m
        return np.array([x, y, z], dtype=np.float32)

    def on_image(self, msg: Image):
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = self.face.process(rgb)

        if not res.multi_face_landmarks or self.fx is None:
            if self.pub_dbg.get_subscription_count():
                self.pub_dbg.publish(self.bridge.cv2_to_imgmsg(frame, "bgr8"))
            return

        lm = res.multi_face_landmarks[0].landmark
        def pix(idx):
            v = lm[idx]
            return np.array([v.x * w, v.y * h], dtype=np.float32)
        pL, pR, pU, pD = pix(LAND["L"]), pix(LAND["R"]), pix(LAND["UP"]), pix(LAND["DN"])
        center = 0.5 * (pL + pR)

        mouth_w = np.linalg.norm(pR - pL) + 1e-6
        mouth_h = np.linalg.norm(pD - pU)
        ratio = float(mouth_h / mouth_w)
        self.pub_apert.publish(Float32(data=ratio))

        depth_m = None
        if self.use_depth and self.depth_img is not None:
            u, v = int(center[0]), int(center[1])
            k = int(self.get_parameter("depth_patch").value)
            r = k // 2
            u0, u1 = max(0, u - r), min(w, u + r + 1)
            v0, v1 = max(0, v - r), min(h, v + r + 1)
            patch = self.depth_img[v0:v1, u0:u1].astype(np.float32) / 1000.0
            patch = patch[(patch > 0) & np.isfinite(patch)]
            if patch.size > 0:
                depth_m = float(np.median(patch))

        if depth_m is None:
            mouth_w_mm = float(self.get_parameter("assumed_mouth_width_mm").value)
            depth_m = (self.fx * (mouth_w_mm / 1000.0)) / mouth_w
            depth_m = float(np.clip(depth_m, 0.2, 2.0))

        C3 = self.backproject(center[0], center[1], depth_m)
        L3 = self.backproject(pL[0], pL[1], depth_m)
        R3 = self.backproject(pR[0], pR[1], depth_m)

        y_axis = R3 - L3
        y_axis /= np.linalg.norm(y_axis) + 1e-9

        x_axis = -C3
        x_axis /= np.linalg.norm(x_axis) + 1e-9

        z_axis = np.cross(x_axis, y_axis)
        if np.linalg.norm(z_axis) < 1e-6:
            z_axis = np.array([0, 0, 1], dtype=np.float32)
        else:
            z_axis /= np.linalg.norm(z_axis)
        y_axis = np.cross(z_axis, x_axis)
        y_axis /= np.linalg.norm(y_axis) + 1e-9

        qx, qy, qz, qw = quat_from_axes(x_axis, y_axis, z_axis)

        alpha = float(self.ema_alpha)
        if self.state_pos is None:
            self.state_pos = C3
        self.state_pos = alpha * C3 + (1 - alpha) * self.state_pos

        pose = PoseStamped()
        pose.header.stamp = msg.header.stamp
        pose.header.frame_id = self.get_parameter("frame_id").value
        pose.pose.position.x = float(self.state_pos[0])
        pose.pose.position.y = float(self.state_pos[1])
        pose.pose.position.z = float(self.state_pos[2])
        pose.pose.orientation.x = qx
        pose.pose.orientation.y = qy
        pose.pose.orientation.z = qz
        pose.pose.orientation.w = qw
        self.pub_pose.publish(pose)

        if self.pub_dbg.get_subscription_count():
            for p in [pL, pR, pU, pD, center]:
                cv2.circle(frame, tuple(p.astype(int)), 3, (0, 255, 0), -1)
            cv2.putText(frame, f"ratio={ratio:.3f}", (20, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.putText(frame, f"Z={depth_m:.3f} m", (20, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            self.pub_dbg.publish(self.bridge.cv2_to_imgmsg(frame, "bgr8"))

def main():
    rclpy.init()
    node = MouthTracker()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
    main()
