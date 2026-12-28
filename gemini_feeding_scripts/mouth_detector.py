# mouth_detector.py

import cv2
import mediapipe as mp
import numpy as np

# --- 初始化 MediaPipe ---
# Face Mesh 提供了精细的人脸关键点
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,      # 处理视频流
    max_num_faces=1,              # 只关注一个人，避免干扰
    refine_landmarks=True,        # 开启虹膜和嘴唇的精细化关键点
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# --- 定义常量 ---
# 嘴唇中心的关键点索引 (索引0是上下唇之间的中心点，更精确)
LIP_CENTER_INDEX = 0 

# 相机内参 (!!! 关键：必须通过相机标定获得 !!!)
# 这是一个示例值，实际应用中精度严重依赖于标定结果
# fx, fy 是焦距; cx, cy 是光学中心
# 你可以使用OpenCV的棋盘格标定法来获取这些值
FOCAL_LENGTH_X = 600  # 估算的x轴焦距
FOCAL_LENGTH_Y = 600  # 估算的y轴焦距
CAM_CENTER_X = 320    # 假设图像宽度为640
CAM_CENTER_Y = 240    # 假设图像高度为480

# 已知物理尺寸，用于深度估算
# 我们可以使用两眼之间的距离，这比整张脸的宽度更稳定
# 真实世界中成年人两眼瞳孔间距大约为 63mm
KNOWN_EYE_DISTANCE_METERS = 0.063 
# MediaPipe中对应左右眼内部眼角的索引
LEFT_EYE_INDEX = 33
RIGHT_EYE_INDEX = 263

# --- 主程序 ---
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("无法打开摄像头")
    exit()

while cap.isOpened():
    success, image = cap.read()
    if not success:
        print("忽略空的摄像头帧")
        continue

    # 为了性能，将图像标记为不可写
    image.flags.setflags(write=False)
    # 将 BGR 图像转换为 RGB
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # 处理图像，得到结果
    results = face_mesh.process(image_rgb)

    # 恢复图像为可写
    image.flags.setflags(write=True)

    if results.multi_face_landmarks:
        # 我们只处理检测到的第一张脸
        face_landmarks = results.multi_face_landmarks[0]
            
        # --- 步骤1: 提取嘴唇中心点的2D像素坐标 ---
        mouth_landmark = face_landmarks.landmark[LIP_CENTER_INDEX]
        img_h, img_w, _ = image.shape
        # 得到嘴巴在图像上的 (x, y) 像素坐标
        mouth_px = (mouth_landmark.x * img_w, mouth_landmark.y * img_h)

        # --- 步骤2: 估算深度 Z (从像素尺寸到真实距离) ---
        # 使用更稳定的人眼间距来估算
        left_eye_pt = face_landmarks.landmark[LEFT_EYE_INDEX]
        right_eye_pt = face_landmarks.landmark[RIGHT_EYE_INDEX]
        
        # 计算像素距离
        eye_pixel_distance = np.sqrt(
            ((left_eye_pt.x - right_eye_pt.x) * img_w)**2 + 
            ((left_eye_pt.y - right_eye_pt.y) * img_h)**2
        )
        
        # 应用相似三角形原理估算深度 Z
        # Z = (真实宽度 * 焦距) / 像素宽度
        # 这里我们用平均焦距来简化
        avg_focal_length = (FOCAL_LENGTH_X + FOCAL_LENGTH_Y) / 2
        depth_z_meters = (KNOWN_EYE_DISTANCE_METERS * avg_focal_length) / eye_pixel_distance

        # --- 步骤3: 计算相机坐标系下的 X 和 Y ---
        # 同样是相似三角形的逆运算
        # X = (像素x - 光心cx) * Z / 焦距fx
        cam_x_meters = (mouth_px[0] - CAM_CENTER_X) * depth_z_meters / FOCAL_LENGTH_X
        cam_y_meters = (mouth_px[1] - CAM_CENTER_Y) * depth_z_meters / FOCAL_LENGTH_Y

        # --- 最终结果 ---
        # 嘴巴在相机坐标系下的 (X, Y, Z) 坐标（单位：米）
        mouth_coords_in_camera = (cam_x_meters, cam_y_meters, depth_z_meters)
        
        # --- 可视化 ---
        cv2.circle(image, (int(mouth_px[0]), int(mouth_px[1])), 5, (0, 255, 0), -1)
        cv2.putText(image, f"X:{cam_x_meters:.2f}m Y:{cam_y_meters:.2f}m Z:{depth_z_meters:.2f}m",
                    (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    # 显示结果图像
    cv2.imshow('AI Feeding Robot - Mouth Detector', image)
    
    # 按下 'ESC' 键退出
    if cv2.waitKey(5) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
