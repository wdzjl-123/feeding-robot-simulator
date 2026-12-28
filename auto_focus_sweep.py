import cv2, subprocess, numpy as np

DEV="/dev/video0"
def set_focus(v):
    subprocess.run(["v4l2-ctl","-d",DEV,"--set-ctrl",f"focus_automatic_continuous=0"], check=True)
    subprocess.run(["v4l2-ctl","-d",DEV,"--set-ctrl",f"focus_absolute={v}"], check=True)

cap=cv2.VideoCapture(0)
best=(None,-1)
for v in range(60, 201, 5):  # 按需改扫描范围
    set_focus(v)
    for _ in range(3): ret,frame=cap.read()
    if not ret: continue
    g=cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    score=cv2.Laplacian(g, cv2.CV_64F).var()  # 清晰度指标(越大越清晰)
    if score>best[1]: best=(v,score)
    cv2.putText(frame,f"focus={v} score={score:.1f}",(20,40),cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)
    cv2.imshow("preview",frame);
    if cv2.waitKey(50)==27: break
cap.release(); cv2.destroyAllWindows()
print("Best focus:", best)
set_focus(best[0])
