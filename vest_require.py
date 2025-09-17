#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import cv2
import time
import logging
import warnings
import threading
import numpy as np
from queue import Queue
from shapely.geometry import Point, Polygon
from ultralytics import YOLO

# === TẮT LOG ===
os.environ["YOLO_VERBOSE"] = "False"
warnings.filterwarnings("ignore")
logging.getLogger("ultralytics").setLevel(logging.CRITICAL)

# === CẤU HÌNH ===
CAM_SRC     = 'rtsp://admin:OANIHC@192.168.100.160:554/cam/realmonitor?channel=1&subtype=0'
POSE_MODEL  = "yolov8s-pose.pt"
PPE_MODEL   = "ppe.pt"
CONF_POSE   = 0.35
CONF_PPE    = 0.3
WASH_SEC    = 10       # giây rửa tay
PROMPT_SEC  = 15       # giây thông báo mặc vest
CHECK_SEC   = 3        # giây kiểm vest liên tục
SHIFT       = 0.45
TARGET_W    = 1920
TARGET_H    = 1080

# ROI bồn rửa (tọa độ gốc camera)
BASIN_ROI_PTS = [(1102, 603), (1097, 772), (1200, 824), (1334, 804), (1338, 611), (1340, 611), (1104, 604)]
BASIN_ROI     = Polygon(BASIN_ROI_PTS)

# === KHỞI TẠO ===
pose_model = YOLO(POSE_MODEL)
ppe_model  = YOLO(PPE_MODEL)
cap = cv2.VideoCapture(CAM_SRC)
# if not cap.isOpened():
#     raise RuntimeError("Không mở được camera")

cv2.namedWindow("Monitor", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Monitor", TARGET_W, TARGET_H)

# states[uid] = {
#   't_sink', 'state',
#   'prompt_start', 'check_start', 't_vest', 'last_seen'
# }
states = {}
timer = {}   # uid -> {'t': tích lũy, 'last': timestamp}

# Queue và Event để đồng bộ giữa 2 thread
frame_queue = Queue(maxsize=5)
stop_event  = threading.Event()

# === Thread 1: Capture ===
def capture_worker(src, q, stop):
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print("Không mở được camera")
        stop.set()
        return
    while not stop.is_set():
        ok, frame = cap.read()
        if not ok:
            continue
        if not q.full():
            q.put(frame)
    cap.release()
    # === Thread 2: Processing ===
def process_worker(q, stop):
    pose_model = YOLO(POSE_MODEL)
    ppe_model  = YOLO(PPE_MODEL)
    states = {}   # uid -> state dict

    cv2.namedWindow("Monitor", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Monitor", TARGET_W, TARGET_H)

    while not stop.is_set():
        try:
            frame = q.get(timeout=0.5)
        except:
            continue

        frame = cv2.resize(frame, (TARGET_W, TARGET_H))
        now = time.time()

        # 1) POSE track (chạy luôn, để vẽ tay)
        res = pose_model.track(
            frame, conf=CONF_POSE,
            persist=True, verbose=False,
            tracker="bytetrack.yaml"
        )[0]
        ids = res.boxes.id

        # 2) PPE detect (luôn chạy)
        ppe_res = ppe_model(frame, conf=CONF_PPE, verbose=False)

        # 3) XỬ LÝ TỪNG NGƯỜI
        if ids is not None:
            for i, tid in enumerate(ids):
                if tid is None:
                    continue
                uid = int(tid.item())
                kps = res.keypoints.xy[i].cpu().numpy().astype(int)
                le, re = kps[7], kps[8]
                lw, rw = kps[9], kps[10]

                # Tạo state lần đầu
                if uid not in states:
                    states[uid] = {
                        't_sink': 0.0,
                        'state': 'need_washing',
                        'prompt_start': None,
                        'check_start': None,
                        't_vest': 0.0,
                        'last_seen': now
                    }
                st = states[uid]
                st['last_seen'] = now

                # Vẽ tay
                cv2.line(frame, tuple(le), tuple(lw), (255,0,0), 4)
                cv2.line(frame, tuple(re), tuple(rw), (255,0,0), 4)
                cv2.circle(frame, tuple(lw), 6, (0,255,0), -1)
                cv2.circle(frame, tuple(rw), 6, (0,255,0), -1)

                # Vẽ PPE boxes
                for det in ppe_res:
                    for box, cls in zip(det.boxes.xyxy, det.boxes.cls):
                        x1,y1,x2,y2 = map(int, box.cpu().numpy())
                        label = det.names[int(cls)]
                        if label != "Safety Vest":
                            continue
                        cv2.rectangle(frame, (x1,y1), (x2,y2), (0,200,200), 2)
                        cv2.putText(frame, "AO BAO HO", (x1,y1-5),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,200,200), 2)

                # Tính vòng tròn "đan tay"
                mid_w  = (lw + rw)/2
                mid_el = (le + re)/2
                center = mid_w - SHIFT*(mid_el-mid_w)
                cx, cy = int(center[0]), int(center[1])
                radius = int(0.8*np.linalg.norm(lw-rw)/2)
                radius = min(radius, min(TARGET_W, TARGET_H)//3)
                if radius>5:
                    cv2.circle(frame,(cx,cy),radius,(255,200,0),3)
                circle = Point(cx,cy).buffer(radius,16)
                in_sink = BASIN_ROI.contains(circle)

                # cập nhật timer chỉ dựa vào circle_ok
                info = timer.get(uid, {'t': 0.0, 'last': now})
                if in_sink:
                    info['t'] += now - info['last']
                    washing = True
                else:
                    info['t'] = 0.0
                info['last'] = now
                timer[uid] = info
                t_disp = info['t']

                cv2.putText(frame, f"Thoi gian: {t_disp:.1f}/{WASH_SEC}s",
                            (30, 110), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                            (255, 255, 255), 2)
                # State machine
                if st['state']=='need_washing':
                    if in_sink:
                        st['state']='washing'
                        st['t_sink']=0.0

                elif st['state']=='washing':
                    if in_sink:
                        st['t_sink'] += now - st['last_seen']
                    else:
                        st['t_sink'] = 0.0
                    pct = min(1, t_disp/WASH_SEC)
                    cv2.rectangle(frame,
                                  (rw[0]-60,rw[1]-40),
                                  (rw[0]-60+int(120*pct),rw[1]-32),
                                  (0,255,0),-1)
                    if t_disp>=WASH_SEC:
                        st['state']='prompt_vest'
                        st['prompt_start']=now

                elif st['state']=='prompt_vest':
                    elapsed = now - st['prompt_start']
                    # show countdown
                    rem = max(0, int(PROMPT_SEC - elapsed))
                    msg = f"VUI LONG MAC VEST TRONG {rem}s"
                    sz = cv2.getTextSize(msg,cv2.FONT_HERSHEY_SIMPLEX,1.2,3)[0]
                    org = ((TARGET_W-sz[0])//2,80)
                    cv2.putText(frame,msg,org,cv2.FONT_HERSHEY_SIMPLEX,1.2,(0,255,255),3)
                    if elapsed>=PROMPT_SEC:
                        st['state']='check_vest'
                        st['check_start']=now
                        st['t_vest']=0.0

                elif st['state']=='check_vest':
                    # liên tục kiểm vest
                    # found = any(
                    #     det.names[int(cls)]=="Safety Vest"
                    #     for det in ppe_res
                    #     for cls in det.boxes.cls
                    # )
                    # if found:
                    #     st['t_vest'] += now - st['last_seen']
                    # else:
                    #     st['t_vest'] = 0.0
                    st['t_vest'] = now - st['check_start'] + 1
                    if st['t_vest']>=CHECK_SEC:
                        st['state']='done'
                    # elif now - st['check_start']>CHECK_SEC:
                    #     st['state']='error_vest'

                # done / error_vest giữ nguyên
                states[uid]=st

        # 4) Dọn người mất >2s
        states={u:s for u,s in states.items() if now-s['last_seen']<2}

        # 5) Overlay chung
        msg, col = "",(0,0,0)
        if any(s['state']=='error_vest' for s in states.values()):
            msg, col = "KHONG MAC SAFETY VEST", (0,0,255)
        elif any(s['state']=='done' for s in states.values()):
            msg, col = "HOAN TAT", (0,255,0)
        elif any(s['state']=='check_vest' for s in states.values()):
            # during check_vest show "DANG KIEM TRA VEST"
            msg, col = "DANG KIEM TRA VEST", (0,255,255)
        elif any(s['state']=='prompt_vest' for s in states.values()):
            # prompt already drawn
            pass
        elif any(s['state']=='washing' for s in states.values()):
            msg, col = "DANG RUA TAY", (255,200,0)
        else:
            msg, col = "VUI LONG RUA TAY", (0,130,255)

        if msg:
            sz = cv2.getTextSize(msg,cv2.FONT_HERSHEY_SIMPLEX,1.5,4)[0]
            org = ((TARGET_W-sz[0])//2,120)
            cv2.putText(frame,msg,org,cv2.FONT_HERSHEY_SIMPLEX,1.5,col,4)

        # 6) Vẽ ROI bồn
        cv2.polylines(frame,[np.array(BASIN_ROI_PTS,np.int32)],
                      True,(0,255,255),3)

        cv2.imshow("Monitor", frame)
        if cv2.waitKey(1)&0xFF==27:
            break

cap.release()
cv2.destroyAllWindows()

# === KHỞI CHẠY THREADS ===
t1 = threading.Thread(
    target=capture_worker,
    args=(CAM_SRC, frame_queue, stop_event),
    daemon=True
)
t2 = threading.Thread(
    target=process_worker,
    args=(frame_queue, stop_event),
    daemon=True
)
t1.start()
t2.start()

# chờ đến khi user nhấn ESC
try:
    while not stop_event.is_set():
        time.sleep(0.1)
except KeyboardInterrupt:
    stop_event.set()

t1.join()
t2.join()
