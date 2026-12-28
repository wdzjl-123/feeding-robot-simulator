import cv2, numpy as np, mediapipe as mp, time

mp_face = mp.solutions.face_mesh
LAND = {"L":61, "R":291, "UP":13, "DN":14}

def pix(lm, w, h):
    return np.array([lm.x * w, lm.y * h], dtype=np.float32)

def main(cam=0):
    cap = cv2.VideoCapture(cam)
    if not cap.isOpened():
        raise RuntimeError("无法打开摄像头")
    with mp_face.FaceMesh(static_image_mode=False, max_num_faces=1,
                          refine_landmarks=True, min_detection_confidence=0.5,
                          min_tracking_confidence=0.5) as fm:
        ema_ratio, alpha = 0.0, 0.6
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = fm.process(rgb)
            if res.multi_face_landmarks:
                lm = res.multi_face_landmarks[0].landmark
                pL, pR = pix(lm[LAND["L"]], w, h), pix(lm[LAND["R"]], w, h)
                pU, pD = pix(lm[LAND["UP"]], w, h), pix(lm[LAND["DN"]], w, h)
                center = 0.5 * (pL + pR)

                mouth_w = np.linalg.norm(pR - pL) + 1e-6
                mouth_h = np.linalg.norm(pD - pU)
                ratio = mouth_h / mouth_w
                ema_ratio = alpha * ratio + (1 - alpha) * ema_ratio

                for p in [pL, pR, pU, pD, center]:
                    cv2.circle(frame, tuple(p.astype(int)), 3, (0, 255, 0), -1)
                cv2.line(frame, tuple(pL.astype(int)), tuple(pR.astype(int)), (255, 200, 0), 2)
                cv2.putText(frame, f"mouth_ratio(EMA)={ema_ratio:.3f}",
                            (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                cv2.putText(frame, f"center=({int(center[0])},{int(center[1])})",
                            (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.imshow("mouth demo", frame)
            if cv2.waitKey(1) & 0xFF == 27:
                break
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
