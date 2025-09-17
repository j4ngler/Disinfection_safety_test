#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Giam sat vao trang trai – 2 thread: Capture & Processing
 • Khong am thanh, khong dau
 • Kiem tra rua tay bang doan canh tay (elbow -> wrist)
"""

import cv2, time, threading, queue
from shapely.geometry import Point, Polygon
from ultralytics import YOLO

# ── CAU HINH ───────────────────────────────────────────────────────────────
CAM_SRC   = 'rtsp://admin:OANIHC@192.168.100.160:554/cam/realmonitor?channel=0&subtype=1'
POSE_MODEL = 'yolov8s-pose.pt'
PPE_MODEL  = 'ppe.pt'
CONF_POSE, CONF_PPE = 0.35, 0.5

QUEUE_ROI_PTS = [(1859,312),(859,334),(749,336),(739,1081),(861,1210),
                 (969,1238),(1340,1220),(1750,1209),(1889,1145),(1929,1120),
                 (1941,829),(1932,350),(1919,310),(1858,314)]
BASIN_ROI_PTS = [(1454,801),(1338,818),(1330,912),(1469,987),
                 (1585,970),(1592,850)]
QUEUE_ROI = Polygon(QUEUE_ROI_PTS)
BASIN_ROI = Polygon(BASIN_ROI_PTS)

WASH_REQ = 30          # so giay can ru a tay
SCALE    = 0.55        # ty le cua cua so hien thi

# xuong COCO‑17
SKELETON = [(5,7),(7,9),(6,8),(8,10),(5,6),(5,11),(6,12),
            (11,12),(11,13),(12,14),(13,15),(14,16)]

# ── HAM TIEN ICH ───────────────────────────────────────────────────────────
def in_roi(pt, roi: Polygon) -> bool:
    return roi.contains(Point(pt))

def draw_roi(img, pts, color):
    for i in range(len(pts)):
        cv2.line(img, pts[i], pts[(i+1)%len(pts)], color, 2)

def draw_skeleton(img, kps):
    for x, y in kps:
        cv2.circle(img, (x, y), 3, (0, 255, 0), -1)
    for a, b in SKELETON:
        x1, y1 = kps[a]; x2, y2 = kps[b]
        cv2.line(img, (x1, y1), (x2, y2), (0, 255, 255), 2)

def forearm_in_sink(elbow, wrist, basin: Polygon, thresh=3):
    """
    Kiem tra xem it nhat `thresh` trong 5 diem chia deu tren doan elbow‑wrist
    nam trong BASIN_ROI.
    """
    pts = [(int(elbow[0] + t*(wrist[0]-elbow[0])),
            int(elbow[1] + t*(wrist[1]-elbow[1])))
           for t in (0.0, 0.25, 0.5, 0.75, 1.0)]
    return sum(basin.contains(Point(p)) for p in pts) >= thresh

# ── THREAD 1: Capture ──────────────────────────────────────────────────────
def capture_worker(cap, q: queue.Queue, stop_event):
    while not stop_event.is_set():
        ok, frame = cap.read()
        if ok and not q.full():
            q.put(frame)
    cap.release()

# ── THREAD 2: Processing ───────────────────────────────────────────────────
def process_worker(q: queue.Queue, stop_event):
    pose = YOLO(POSE_MODEL)
    ppe  = YOLO(PPE_MODEL)
    trackers = {}  # uid -> trang thai
    notify_txt, notify_color, notify_until = "", (0,0,255), 0

    cv2.namedWindow("Farm Entry Monitor", cv2.WINDOW_NORMAL)

    def notify(msg, color=(0,0,255)):
        nonlocal notify_txt, notify_color, notify_until
        notify_txt, notify_color = msg, color
        notify_until = time.time() + 3

    while not stop_event.is_set():
        try:
            frame = q.get(timeout=0.5)
        except queue.Empty:
            continue
        now = time.time()

        # ── POSE + TRACK ────────────────────────────────────────────────
        res = pose.track(frame, conf=CONF_POSE,
                         persist=True, tracker="bytetrack.yaml")[0]
        ids = res.boxes.id
        centers = {}  # uid -> (cx,cy,xyxy,kps)

        if ids is not None:
            for i, tid in enumerate(ids):
                if tid is None:
                    continue
                uid = int(tid.item())
                xyxy = res.boxes.xyxy[i].cpu().numpy()
                cx, cy = (xyxy[0]+xyxy[2])//2, (xyxy[1]+xyxy[3])//2
                kps = res.keypoints.xy[i].cpu().numpy().astype(int)

                lw  = tuple(kps[9]);  rw  = tuple(kps[10])  # wrist
                le  = tuple(kps[7]);  re  = tuple(kps[8])   # elbow

                centers[uid] = (cx, cy, xyxy, kps)
                draw_skeleton(frame, kps)

                st = trackers.get(uid,
                                  {'washed':False,'vest':False,
                                   't_sink':0,'tick':now,'last':now})
                st['last'] = now

                if not st['washed']:
                    if not in_roi((cx,cy), QUEUE_ROI):
                        notify("Di sai lan, vui long xep hang!", (0,0,255))

                    l_ok = forearm_in_sink(le, lw, BASIN_ROI)
                    r_ok = forearm_in_sink(re, rw, BASIN_ROI)

                    if l_ok and r_ok:
                        st['t_sink'] += now - st['tick']
                        if st['t_sink'] >= WASH_REQ:
                            st['washed'] = True
                            notify("Da rua tay du 30 giay!", (0,255,255))
                    st['tick'] = now

                trackers[uid] = st

        # ── PPE DETECTION ───────────────────────────────────────────────
        res_ppe = ppe(frame, conf=CONF_PPE, verbose=False)
        for det in res_ppe:
            for box, cls in zip(det.boxes.xyxy, det.boxes.cls):
                lbl = det.names[int(cls)]
                if lbl not in ("Safety Vest", "NO-Safety Vest"):
                    continue
                x1,y1,x2,y2 = map(int, box.cpu().numpy())
                cx,cy = (x1+x2)//2,(y1+y2)//2
                best_uid, best_d = None, 1e9
                for uid, (px,py,_,_) in centers.items():
                    d = abs(px-cx)+abs(py-cy)
                    if d < best_d:
                        best_uid, best_d = uid, d
                if best_uid is None:
                    continue
                trackers[best_uid]['vest'] = (lbl == "Safety Vest")

        # ── HIEN THI & CANH BAO ─────────────────────────────────────────
        for uid, st in list(trackers.items()):
            if now - st['last'] > 3:
                if not (st['washed'] and st['vest']):
                    notify("Ra khoi khung khi CHUA xong thu tuc!", (0,0,255))
                else:
                    notify("Hoan tat thu tuc!", (0,255,0))
                trackers.pop(uid)
                continue

            cx,cy,xyxy,_ = centers.get(uid,(0,0,[0,0,0,0],None))
            x1,y1,x2,y2 = map(int, xyxy)

            # tien do rua tay
            if not st['washed']:
                pct = min(1, st['t_sink']/WASH_REQ)
                cv2.rectangle(frame,(int(cx-40),int(cy-80)),
                              (int(cx-40+80*pct),int(cy-70)),(0,255,0),-1)

            # khung & trang thai
            if st['washed'] and st['vest']:
                status, color = "Hoan tat", (0,255,0)
            else:
                status, color = "Chua dung thu tuc", (0,0,255)
            cv2.rectangle(frame,(x1,y1),(x2,y2),color,2)
            cv2.putText(frame,status,(x1,y1-10),0,0.6,color,2)

        # thong bao overlay
        if now < notify_until and notify_txt:
            size = cv2.getTextSize(notify_txt, 0, 1.0, 2)[0]
            org  = ((frame.shape[1]-size[0])//2, 60)
            cv2.putText(frame, notify_txt, org, 0, 1.0, notify_color, 3)

        draw_roi(frame, QUEUE_ROI_PTS, (255,0,0))
        draw_roi(frame, BASIN_ROI_PTS, (0,255,255))

        disp = cv2.resize(frame, None, fx=SCALE, fy=SCALE,
                          interpolation=cv2.INTER_AREA)
        cv2.imshow("Farm Entry Monitor", disp)
        if cv2.waitKey(1) & 0xFF == 27:
            stop_event.set()
        q.task_done()

    cv2.destroyAllWindows()

# ── MAIN ───────────────────────────────────────────────────────────────────
def main():
    cap = cv2.VideoCapture(CAM_SRC)
    if not cap.isOpened():
        print("Khong mo duoc camera"); return
    q    = queue.Queue(maxsize=5)
    stop = threading.Event()

    threading.Thread(target=capture_worker,
                     args=(cap,q,stop), daemon=True).start()
    threading.Thread(target=process_worker,
                     args=(q,stop), daemon=True).start()

    while not stop.is_set():
        time.sleep(0.2)

if __name__ == "__main__":
    main()
