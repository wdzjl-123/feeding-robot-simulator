#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import cv2 as cv
import numpy as np
from pathlib import Path
import time

# ==== 按你的棋盘参数改这里 ====
PATTERN_SIZE = (11, 8)        # (cols, rows) 内角点
SQUARE_SIZE  = 0.003          # 米
SAVE_DIR     = Path("./calib_images")  # 采集到的有效图像保存处
OUT_YAML     = Path("./camera_intrinsics.yaml")

SAVE_DIR.mkdir(parents=True, exist_ok=True)

# 生成单张棋盘在世界坐标的3D点(位于z=0平面)
objp = np.zeros((PATTERN_SIZE[0]*PATTERN_SIZE[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:PATTERN_SIZE[0], 0:PATTERN_SIZE[1]].T.reshape(-1, 2)
objp *= SQUARE_SIZE

def write_opencv_yaml(path, img_size, K, D):
    fs = cv.FileStorage(str(path), cv.FILE_STORAGE_WRITE)
    fs.write("image_width", int(img_size[0]))
    fs.write("image_height", int(img_size[1]))
    fs.write("camera_matrix", K)
    fs.write("distortion_coefficients", D.reshape(1, -1))
    fs.release()
    print(f"[OK] 内参已写入: {path}")

def main():
    cap = cv.VideoCapture(0)  # 如需别的相机，改索引或传RTSP/文件
    if not cap.isOpened():
        raise RuntimeError("无法打开摄像头")

    print("""
操作提示：
  - 当画面出现绿色角点网格时，按 S 保存当前视角
  - 至少收集 15~25 张，覆盖不同距离、角度、位置、光照
  - 按 C 开始标定；按 Q 退出
""")
    shot = 0
    while True:
        ok, frame = cap.read()
        if not ok: break
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        ret, corners = cv.findChessboardCorners(
            gray, PATTERN_SIZE,
            flags=cv.CALIB_CB_ADAPTIVE_THRESH + cv.CALIB_CB_NORMALIZE_IMAGE + cv.CALIB_CB_FAST_CHECK
        )
        vis = frame.copy()
        if ret:
            # 角点亚像素精炼
            cv.cornerSubPix(gray, corners, (11,11), (-1,-1),
                            criteria=(cv.TERM_CRITERIA_EPS+cv.TERM_CRITERIA_MAX_ITER, 30, 1e-3))
            cv.drawChessboardCorners(vis, PATTERN_SIZE, corners, True)
            cv.putText(vis, "DETECTED", (20,40), cv.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

        cv.putText(vis, f"Saved: {shot}", (20,80), cv.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
        cv.imshow("Capture for Calibration", vis)
        k = cv.waitKey(1) & 0xFF
        if k in (ord('q'), ord('Q')):
            break
        elif k in (ord('s'), ord('S')) and ret:
            fn = SAVE_DIR / f"img_{int(time.time()*1000)}.png"
            cv.imwrite(str(fn), frame)
            shot += 1
            print(f"[+] 保存: {fn}")
        elif k in (ord('c'), ord('C')):
            break

    cap.release()
    cv.destroyAllWindows()

    # 读取保存的图片并执行标定
    imgs = sorted(list(SAVE_DIR.glob("*.png")))
    if len(imgs) < 10:
        print("[WARN] 有效图片少于10张，建议多采集一些。")
    objpoints, imgpoints = [], []
    imsize = None
    for p in imgs:
        img = cv.imread(str(p))
        gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
        if imsize is None:
            imsize = gray.shape[1], gray.shape[0]
        ret, corners = cv.findChessboardCorners(gray, PATTERN_SIZE,
                                                flags=cv.CALIB_CB_ADAPTIVE_THRESH + cv.CALIB_CB_NORMALIZE_IMAGE)
        if ret:
            cv.cornerSubPix(gray, corners, (11,11), (-1,-1),
                            (cv.TERM_CRITERIA_EPS+cv.TERM_CRITERIA_MAX_ITER, 40, 1e-3))
            objpoints.append(objp.copy())
            imgpoints.append(corners)
    if not objpoints:
        raise RuntimeError("没有检测到任何有效棋盘，检查 PATTERN_SIZE 是否为 (11,8)")

    rms, K, D, rvecs, tvecs = cv.calibrateCamera(
        objpoints, imgpoints, (imsize[0], imsize[1]), None, None,
        flags=cv.CALIB_RATIONAL_MODEL
    )
    print(f"[RESULT] RMS reprojection error: {rms:.4f}")
    print("K=\n", K)
    print("D=\n", D.ravel())
    write_opencv_yaml(OUT_YAML, imsize, K, D)

if __name__ == "__main__":
    main()
