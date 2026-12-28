#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rclpy
from rclpy.node import Node
import tf2_ros
import geometry_msgs.msg
import cv2
import mediapipe as mp
import numpy as np

# --- 常量定义 ---
LIP_CENTER_INDEX = 0 
FOCAL_LENGTH_X = 600
FOCAL_LENGTH_Y = 600
CAM_CENTER_X = 320
CAM_CENTER_Y = 240
KNOWN_EYE_DISTANCE_METERS = 0.063 
LEFT_EYE_INDEX = 33
RIGHT_EYE_INDEX = 263

class MouthDetectorNode(Node):
    def __init__(self):
        super().__init__('mouth_detector_node')
        
        self.tf_broadcaster = tf2_ros.TransformBroadcaster(self)
        
        self.face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            self.get_logger().error("无法打开摄像头")
            rclpy.shutdown()

        self.timer = self.create_timer(0.03, self.timer_callback)

    def timer_callback(self):
        success, image = self.cap.read()
        if not success:
            return

        # --- 代码修正 ---
        # 为了性能，将图像标记为不可写
        image.flags.writeable = False
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(image_rgb)
        # 恢复图像为可写
        image.flags.writeable = True
        # --- 代码修正结束 ---

        if results.multi_face_landmarks:
            face_landmarks = results.multi_face_landmarks[0]
            
            mouth_landmark = face_landmarks.landmark[LIP_CENTER_INDEX]
            img_h, img_w, _ = image.shape
            mouth_px = (mouth_landmark.x * img_w, mouth_landmark.y * img_h)

            left_eye_pt = face_landmarks.landmark[LEFT_EYE_INDEX]
            right_eye_pt = face_landmarks.landmark[RIGHT_EYE_INDEX]
            
            eye_pixel_distance = np.sqrt(
                ((left_eye_pt.x - right_eye_pt.x) * img_w)**2 + 
                ((left_eye_pt.y - right_eye_pt.y) * img_h)**2
            )
            
            if eye_pixel_distance > 0:
                avg_focal_length = (FOCAL_LENGTH_X + FOCAL_LENGTH_Y) / 2
                depth_z_meters = (KNOWN_EYE_DISTANCE_METERS * avg_focal_length) / eye_pixel_distance

                cam_x_meters = (mouth_px[0] - CAM_CENTER_X) * depth_z_meters / FOCAL_LENGTH_X
                cam_y_meters = (mouth_px[1] - CAM_CENTER_Y) * depth_z_meters / FOCAL_LENGTH_Y

                mouth_coords_in_camera = (cam_x_meters, cam_y_meters, depth_z_meters)
                
                t = geometry_msgs.msg.TransformStamped()
                
                t.header.stamp = self.get_clock().now().to_msg()
                t.header.frame_id = "camera_link"
                t.child_frame_id = "mouth_target"
                
                cv_x, cv_y, cv_z = mouth_coords_in_camera
                
                t.transform.translation.x = cv_z
                t.transform.translation.y = -cv_x
                t.transform.translation.z = -cv_y
                t.transform.rotation.w = 1.0

                self.tf_broadcaster.sendTransform(t)

def main(args=None):
    rclpy.init(args=args)
    
    node = MouthDetectorNode()
    
    rclpy.spin(node)
    
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
