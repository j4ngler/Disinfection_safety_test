#!/usr/bin/env python3
import cv2

# —— KÍCH THƯỚC CHUẨN ——
REF_W, REF_H = 1920, 1080        # toạ độ sẽ được in ra
TARGET_W, TARGET_H = 1920, 1080  # cửa sổ hiển thị (giữ nguyên)

CAM_ID = 'rtsp://admin:OANIHC@192.168.100.160:554/cam/realmonitor?channel=1&subtype=0'

# —— MÀU ROI CHO 3 CÔNG ĐOẠN ——
COLOR_QUEUE = (255,0,0)              # Đỏ - Khu vực xếp hàng → Dép đỏ
COLOR_BASIN = (0,255,255)            # Vàng - Khu vực rửa tay → Dép vàng
COLOR_FOOT_DISINFECTION = (0,0,255)  # Xanh dương - Khu vực nhúng chân

queue_pts, basin_pts, foot_disinfection_pts = [], [], []
mode = None

def mouse(evt, x, y, *_):
    if evt == cv2.EVENT_LBUTTONDOWN and mode:
        pt = (int(x * REF_W / TARGET_W), int(y * REF_H / TARGET_H))
        if mode == 'q':
            queue_pts.append(pt)
        elif mode == 'b':
            basin_pts.append(pt)
        elif mode == 'f':
            foot_disinfection_pts.append(pt)

def draw(img, pts, color):
    for i,(px,py) in enumerate(pts):
        qx, qy = int(px * TARGET_W / REF_W), int(py * TARGET_H / REF_H)
        cv2.circle(img,(qx,qy),4,color,-1)
        if i: cv2.line(img, (int(pts[i-1][0]*TARGET_W/REF_W),
                             int(pts[i-1][1]*TARGET_H/REF_H)),
                           (qx,qy), color, 2)

cap = cv2.VideoCapture(CAM_ID)
cv2.namedWindow("ROI Editor - 3 Cong Doan", cv2.WINDOW_NORMAL)
cv2.setMouseCallback("ROI Editor - 3 Cong Doan", mouse)

while True:
    ok, frame = cap.read()
    if not ok: break
    disp = cv2.resize(frame, (TARGET_W, TARGET_H))
    
    # Vẽ các ROI
    draw(disp, queue_pts, COLOR_QUEUE)
    draw(disp, basin_pts, COLOR_BASIN)
    draw(disp, foot_disinfection_pts, COLOR_FOOT_DISINFECTION)
    
    # Hướng dẫn
    cv2.putText(disp,"q:Queue(Đỏ→Dép đỏ)  b:Basin(Vàng→Dép vàng)  f:Foot(Xanh→Nhúng chân)  s:Save  r:Reset  Esc:Exit",
                (20,50),0,0.8,(0,255,0),2)
    
    # Hiển thị thông tin
    cv2.putText(disp,f"Queue: {len(queue_pts)} points", (20,80),0,0.6,(255,0,0),2)
    cv2.putText(disp,f"Basin: {len(basin_pts)} points", (20,100),0,0.6,(0,255,255),2)
    cv2.putText(disp,f"Foot: {len(foot_disinfection_pts)} points", (20,120),0,0.6,(0,0,255),2)
    
    cv2.imshow("ROI Editor - 3 Cong Doan", disp)

    k = cv2.waitKey(1)&0xFF
    if k in (ord('q'),ord('b'),ord('f')): 
        mode = chr(k)
    elif k==ord('r'): 
        if mode == 'q':
            queue_pts.clear()
        elif mode == 'b':
            basin_pts.clear()
        elif mode == 'f':
            foot_disinfection_pts.clear()
    elif k==ord('s'):
        print("QUEUE_ROI_PTS =", queue_pts)
        print("BASIN_ROI_PTS =", basin_pts)
        print("FOOT_DISINFECTION_ROI_PTS =", foot_disinfection_pts)
        break
    elif k==27: break

cap.release(); cv2.destroyAllWindows()
