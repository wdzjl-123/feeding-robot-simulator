import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import Header
from message_filters import ApproximateTimeSynchronizer, Subscriber
import numpy as np
import cv2
from cv_bridge import CvBridge
import tf2_ros
import tf2_geometry_msgs

class PixelTo3D(Node):
    def __init__(self):
        super().__init__('pixel_to_3d')
        self.bridge = CvBridge()
        self.cam_info = None
        self.declare_parameter('camera_ns', '/camera')
        cam = self.get_parameter('camera_ns').get_parameter_value().string_value
        self.pub = self.create_publisher(PoseStamped, 'feeder/target_pose', 10)
        self.sub_click = self.create_subscription(PoseStamped, 'feeder/click_pixel', self.on_click, 10)
        self.cam_info_sub = self.create_subscription(CameraInfo, f'{cam}/color/camera_info', self.on_info, 10)
        self.sub_color = Subscriber(self, Image, f'{cam}/color/image_raw')
        self.sub_depth = Subscriber(self, Image, f'{cam}/depth/image_rect_raw')
        self.ts = ApproximateTimeSynchronizer([self.sub_color, self.sub_depth], queue_size=10, slop=0.1)
        self.ts.registerCallback(self.on_images)
        self.tfbuf = tf2_ros.Buffer()
        self.tfl = tf2_ros.TransformListener(self.tfbuf, self)
        self.last_color = None
        self.last_depth = None

    def on_info(self, msg: CameraInfo):
        self.cam_info = msg

    def on_images(self, color_msg: Image, depth_msg: Image):
        self.last_color = color_msg
        self.last_depth = depth_msg

    def on_click(self, msg: PoseStamped):
        # 复用 PoseStamped 传像素：x=pixel_u, y=pixel_v, z可作 0；frame_id= camera_color_optical_frame
        if self.cam_info is None or self.last_depth is None:
            self.get_logger().warn('No camera info or depth yet')
            return
        u = int(msg.pose.position.x)
        v = int(msg.pose.position.y)
        depth = self.bridge.imgmsg_to_cv2(self.last_depth, desired_encoding='passthrough')
        if not (0 <= v < depth.shape[0] and 0 <= u < depth.shape[1]):
            self.get_logger().warn('Pixel out of range')
            return
        z = float(depth[v, u]) / 1000.0  # mm→m（按相机编码调整）
        if z <= 0.0 or np.isnan(z):
            self.get_logger().warn('Invalid depth at pixel')
            return
        K = np.array(self.cam_info.k).reshape(3,3)
        fx, fy = K[0,0], K[1,1]
        cx, cy = K[0,2], K[1,2]
        x = (u - cx) * z / fx
        y = (v - cy) * z / fy
        # 构造在相机坐标系下的 Pose：位置为 3D 点，姿态默认垂直向下（由工具定义）
        p_cam = PoseStamped()
        p_cam.header = Header(frame_id=self.cam_info.header.frame_id, stamp=self.get_clock().now().to_msg())
        p_cam.pose.position.x = x
        p_cam.pose.position.y = y
        p_cam.pose.position.z = z
        p_cam.pose.orientation.x = 0.0
        p_cam.pose.orientation.y = 0.0
        p_cam.pose.orientation.z = 0.0
        p_cam.pose.orientation.w = 1.0
        try:
            # 相机点 → 工具尖端坐标系的目标（上方预位 + 安全偏移）
            p_base = tf2_geometry_msgs.do_transform_pose(p_cam, self.tfbuf.lookup_transform('base_link', p_cam.header.frame_id, rclpy.time.Time()))
            # 上方预位高度与法向偏移参数化（简单示例）
            safe_lift = 0.04  # m
            p_base.pose.position.z += safe_lift
            p_base.header.frame_id = 'base_link'
            self.pub.publish(p_base)
        except Exception as e:
            self.get_logger().error(f'TF transform failed: {e}')


def main():
    rclpy.init()
    node = PixelTo3D()
    rclpy.spin(node)
    rclpy.shutdown()

if __name__ == '__main__':
    main()
