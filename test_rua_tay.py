#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, cv2, time, logging, warnings, numpy as np
from shapely.geometry import Point, Polygon
from ultralytics import YOLO

# -------- TẮT LOG --------
os.environ["YOLO_VERBOSE"] = "False"
warnings.filterwarnings("ignore")
logging.getLogger("ultralytics").setLevel(logging.CRITICAL)

# -------- CẤU HÌNH --------
CAM_SRC    = 0                       # 0 hoặc RTSP URL
POSE_MODEL = "yolov8s-pose.pt"
CONF_POSE  = 0.35
WASH_SEC   = 30                      # giây để tính "đã rửa tay"
SHIFT      = 0.45                    # 0 = tâm ngay cổ tay, 1 = tâm lên khuỷu
TARGET_W, TARGET_H = 1920, 1080      # cửa sổ hiển thị

# ROI bồn rửa (toạ độ gốc camera)
BASIN_ROI_PTS = [(125,443),(432,432),(353,648),(81,652)]
BASIN_ROI     = Polygon(BASIN_ROI_PTS)

# -------- KHỞI TẠO --------
cap = cv2.VideoCapture(CAM_SRC, cv2.CAP_DSHOW)
if not cap.isOpened():
    raise RuntimeError("Khong mo duoc camera")

model = YOLO(POSE_MODEL)
timer = {}   # uid -> {'t': tích lũy, 'last': timestamp}

cv2.namedWindow("Handwash Monitor", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Handwash Monitor", TARGET_W, TARGET_H)

# -------- VÒNG LẶP CHÍNH --------
while True:
    ok, frame = cap.read()
    if not ok:
        continue
    # đảm bảo đúng kích thước hiển thị
    frame = cv2.resize(frame, (TARGET_W, TARGET_H),
                       interpolation=cv2.INTER_AREA)

    t_now = time.time()
    washed = False
    washing = False
    t_disp = 0.0

    # --- Pose + Track  ---
    res = model.track(frame,
                      conf=CONF_POSE,
                      persist=True,
                      verbose=False,
                      tracker="bytetrack.yaml")[0]
    ids = res.boxes.id

    if ids is not None:
        for i, tid in enumerate(ids):
            if tid is None:
                continue
            uid = int(tid.item())
            kps = res.keypoints.xy[i].cpu().numpy().astype(int)
            # keypoints: 7-elbow L,8-elbow R, 9-wrist L,10-wrist R
            le, re = kps[7], kps[8]
            lw, rw = kps[9], kps[10]

            # vẽ cẳng tay + cổ tay
            cv2.line(frame, tuple(le), tuple(lw), (255,0,0), 4)
            cv2.line(frame, tuple(re), tuple(rw), (255,0,0), 4)
            cv2.circle(frame, tuple(lw), 6, (0,255,0), -1)
            cv2.circle(frame, tuple(rw), 6, (0,255,0), -1)

            # tính tâm vòng tròn (đan tay)
            mid_w  = np.array([(lw[0]+rw[0])/2, (lw[1]+rw[1])/2])
            mid_el = np.array([(le[0]+re[0])/2, (le[1]+re[1])/2])
            center = mid_w - SHIFT*(mid_el - mid_w)
            cx, cy = int(center[0]), int(center[1])

            # bán kính = 0.8 * (khoảng cách 2 cổ tay)/2, giới hạn ≤ 1/3 khung
            radius = int(0.8 * np.linalg.norm(lw-rw) / 2)
            radius = min(radius, int(min(TARGET_W, TARGET_H)/3))

            cv2.circle(frame, (cx, cy), radius, (255,200,0), 3)

            # kiểm hình tròn nằm trọn trong bồn
            circle_geom = Point(cx, cy).buffer(radius, resolution=24)
            circle_ok = BASIN_ROI.contains(circle_geom)

            if radius > 50:
                circle_ok = False
                # cập nhật timer chỉ dựa vào circle_ok
            info = timer.get(uid, {'t': 0.0, 'last': t_now})
            if circle_ok:
                info['t'] += t_now - info['last']
                washing = True
            else:
                info['t'] = 0.0
            info['last'] = t_now
            timer[uid] = info
            t_disp = info['t']

            # progress bar ngay cổ tay phải
            pct = min(1.0, info['t']/WASH_SEC)
            cv2.rectangle(frame,
                          (rw[0]-60, rw[1]-40),
                          (rw[0]-60+int(120*pct), rw[1]-32),
                          (0,255,0), -1)

            if info['t'] >= WASH_SEC:
                washed = True

    # dọn các uid không thấy >2s
    timer = {k:v for k,v in timer.items() if t_now - v['last'] < 2}

    # --- Overlay trạng thái ---
    if washed:
        txt, col = "DA RUA TAY!", (0,255,0)
    elif washing:
        txt, col = "DANG RUA TAY", (0,255,255)
    else:
        txt, col = "KHONG RUA TAY", (0,0,255)

    cv2.putText(frame, f"Trang thai: {txt}", (30, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, col, 3)
    cv2.putText(frame, f"Thoi gian: {t_disp:.1f}/{WASH_SEC}s",
                (30,110), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                (255,255,255), 2)

    # vẽ ROI bồn rửa (vàng)
    cv2.polylines(frame,
                  [np.array(BASIN_ROI_PTS, np.int32)],
                  isClosed=True, color=(0,255,255), thickness=3)

    cv2.imshow("Handwash Monitor", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
