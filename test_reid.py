# test_reid.py
import cv2, time, threading, numpy as np, traceback
from ultralytics import YOLO
from app.reid_osnet import ReIDExtractor
from threading import Lock

# ===== Config =====
W, H = 960, 540
CONF_POSE=0.5; TRACKER='bytetrack.yaml'
REID_EVERY = 60; TTL=10.0; XWIN=5.0; TH_SYNC=0.6
GALLERY_TTL=120.0; EMA=0.7; TH_GAL=0.60; MARGIN=0.08; GID_LOCK_MS=3000
CAM_HOLD_MS=10000; CAM_REUSE_TH=0.52
SAME_CAM_GID_HOLD_MS = 1500

# ===== Models =====
pose_model = YOLO('models/yolov8s-pose.pt'); reid = ReIDExtractor()

# ===== State =====
tracks={'cam_1':{},'cam_2':{}}
local2global={}; gallery={}; gid_members={}; gid_last={}; gid_last_assign={}; last_gid_by_cam={}
gid_counter=1; running=True

# ===== Locks =====
REID_LOCK=Lock(); gid_lock=Lock(); map_lock=Lock()

# ===== Utils =====
def cosine_d(a,b): a=np.asarray(a,np.float32); b=np.asarray(b,np.float32); return 1.0-float(np.dot(a,b))
def aligned_d(v1,v2,H=8,pen=0.02):
    if v1 is None or v2 is None: return 1.0
    C=np.clip(1.0-(v1@v2.T),0.0,2.0); dp=np.full((H,H),1e9,np.float32); dp[0,0]=C[0,0]
    for i in range(H):
        for j in range(H):
            if i==0 and j==0: continue
            a=dp[i-1,j]+C[i,j]+pen if i>0 else 1e9
            b=dp[i,j-1]+C[i,j]+pen if j>0 else 1e9
            c=dp[i-1,j-1]+C[i,j] if i>0 and j>0 else 1e9
            dp[i,j]=min(a,b,c)
    return float(dp[H-1,H-1]/H)
def sim_comb(g1, v1, g2, v2):
    g = 1.0 - cosine_d(g1, g2)
    if g >= 0.70 or g <= 0.35 or (v1 is None or v2 is None): return g
    a = 1.0 - aligned_d(v1, v2); return 0.5*g + 0.5*a
def now_ms(): return int(time.time()*1000)

def new_gid():
    global gid_counter
    with gid_lock: gid=gid_counter; gid_counter+=1; return gid

def set_gid(cam,tid,gid):
    with map_lock:
        local2global[(cam,tid)]=gid; gid_members.setdefault(gid,set()).add((cam,tid))
    last_gid_by_cam[cam]=(gid,now_ms())

def get_gid(cam,tid): return local2global.get((cam,tid))

def merge_gid(src,dst):
    if src==dst: return dst
    with map_lock:
        for k,g in list(local2global.items()):
            if g==src: local2global[k]=dst; gid_members.setdefault(dst,set()).add(k)
        gid_members.pop(src,None)
    gallery.pop(src,None); gid_last.pop(src,None); return dst

def cleanup_tracks():
    now=time.time()
    for cam in ('cam_1','cam_2'):
        for tid in [t for t,f in tracks[cam].items() if now-f['ts']>TTL]: tracks[cam].pop(tid,None)

def cleanup_gallery():
    now=time.time()
    for gid in [g for g,st in gallery.items() if now-st['ts']>GALLERY_TTL]: gallery.pop(gid,None); gid_last.pop(gid,None)

def gid_conflict(gid,g,v,th=TH_GAL):
    st=gallery.get(gid); return False if not st else sim_comb(g,v,st['g'],st['v']) < th

def gid_in_use_recent(cam, gid, hold_ms=SAME_CAM_GID_HOLD_MS):
    tms = now_ms()
    for (c, tid), g in local2global.items():
        if c == cam and g == gid:
            f = tracks[c].get(tid)
            if f and (tms - int(f['ts']*1000)) <= hold_ms: return tid
    return None

# ===== Gán GID từ gallery =====
def assign_batch_from_gallery(cam,tids,G,V):
    tms=now_ms(); claimed_gids=set(); claimed_tids=set(); cand=[]
    for i,tid in enumerate(tids):
        if get_gid(cam,tid) is not None:
            gid=get_gid(cam,tid)
            if gid in gallery:
                old=gallery[gid]['g']; f=EMA*old+(1-EMA)*G[i]; f/=(np.linalg.norm(f)+1e-6)
                gallery[gid].update({'g':f,'v':V[i],'ts':time.time(),'cam':cam})
            continue
        best_gid,best,second=None,-1.0,-1.0
        for gid,st in gallery.items():
            s=sim_comb(G[i],V[i],st['g'],st['v'])
            if s>best: second=best; best=s; best_gid=gid
            elif s>second: second=s
        cand.append((tid,i,best_gid,best,second))
    cand.sort(key=lambda x:x[3],reverse=True)

    for tid,i,bgid,bs,sec in cand:
        if tid in claimed_tids: continue
        ok=False
        if bgid is not None and bgid in gallery:
            same_cam = (gallery[bgid]['cam'] == cam)
            if same_cam and gid_in_use_recent(cam, bgid): bgid = None
            else:
                need_margin = MARGIN if not same_cam else max(0.0, MARGIN - 0.03)  # sửa MARGIN_GALLERY thành MARGIN
                need_th = TH_GAL if not same_cam else min(TH_GAL, CAM_REUSE_TH)  # sửa TH_GALLERY thành TH_GAL
                lock = gid_last_assign.get(bgid)
                if (bs >= need_th and (bs - max(sec, 0.0)) >= need_margin and
                    bgid not in claimed_gids and
                    (not lock or (tms - lock['t_ms']) >= GID_LOCK_MS) and
                    not gid_conflict(bgid, G[i], V[i], need_th)):
                    set_gid(cam, tid, bgid)
                    old = gallery[bgid]['g']; f = EMA*old + (1-EMA)*G[i]; f /= (np.linalg.norm(f)+1e-6)
                    gallery[bgid].update({'g': f, 'v': V[i], 'ts': time.time(), 'cam': cam})
                    gid_last_assign[bgid] = {'cam': cam, 'tid': tid, 't_ms': tms}
                    claimed_gids.add(bgid); claimed_tids.add(tid); ok = True

        if not ok:
            gid = new_gid(); set_gid(cam, tid, gid)
            gallery[gid] = {'g': G[i], 'v': V[i], 'ts': time.time(), 'cam': cam}
            gid_last_assign[gid] = {'cam': cam, 'tid': tid, 't_ms': tms}
            claimed_tids.add(tid)

# ===== Cross-camera match =====
def match_cross():
    a,b=tracks['cam_1'],tracks['cam_2']; pairs=[]
    for t0,f0 in a.items():
        for t1,f1 in b.items():
            if abs(f0['ts']-f1['ts'])>XWIN: continue
            s=sim_comb(f0['g'],f0['v'],f1['g'],f1['v'])
            if s>=TH_SYNC: pairs.append((s,t0,t1))
    pairs.sort(reverse=True,key=lambda x:x[0]); used0=set(); used1=set(); tms=now_ms()
    for s,t0,t1 in pairs:
        if t0 in used0 or t1 in used1: continue
        ga,gb=get_gid('cam_1',t0),get_gid('cam_2',t1)
        if ga is not None and gb is not None and ga==gb: continue
        if (ga and gid_last.get(ga) and tms-gid_last[ga]['t_ms']<GID_LOCK_MS) or (gb and gid_last.get(gb) and tms-gid_last[gb]['t_ms']<GID_LOCK_MS): continue
        if ga and gb and ga!=gb:
            dst,src=min(ga,gb),max(ga,gb)
            if gid_conflict(dst,tracks['cam_1'][t0]['g'],tracks['cam_1'][t0]['v'],TH_GAL) or gid_conflict(dst,tracks['cam_2'][t1]['g'],tracks['cam_2'][t1]['v'],TH_GAL): continue
            use=merge_gid(src,dst); set_gid('cam_1',t0,use); set_gid('cam_2',t1,use)
        elif ga: use=ga; set_gid('cam_2',t1,use)
        elif gb: use=gb; set_gid('cam_1',t0,use)
        else: use=new_gid(); set_gid('cam_1',t0,use); set_gid('cam_2',t1,use)
        gid_last[use]={'cam':'cam_1','tid':t0,'t_ms':tms}
        print(f"[MATCH] 1:{t0} <-> 2:{t1} => {s:.3f} | GID={use}")
        used0.add(t0); used1.add(t1)

class CamReader:
    def __init__(self, index, name):
        self.index = index; self.name = name; self.cap = None; self.latest = None
        self.lock = Lock(); self.running = False

    def open(self):
        for be in (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY):
            cap = cv2.VideoCapture(self.index, be)
            if cap.isOpened():
                # Camera settings về default - đơn giản
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
                cap.set(cv2.CAP_PROP_FPS, 30)
                # Bỏ tất cả các setting tối ưu phức tạp
                self.cap = cap; return True
            if cap: cap.release()
        return False

    def start(self):
        if not self.open(): print(f"[ERR] open cam {self.index}"); return False
        self.running = True; t = threading.Thread(target=self._loop, daemon=True); t.start(); return True

    def _loop(self):
        while self.running:
            ok, frame = self.cap.read()
            if not ok: time.sleep(0.001); continue
            frame = cv2.resize(frame, (W, H))
            with self.lock: self.latest = frame

    def read_latest(self):
        with self.lock: return self.latest.copy() if self.latest is not None else None

    def stop(self): self.running = False; self.cap.release() if self.cap else None

def process_cam(index, win):
    global running
    reader = CamReader(index, win)
    if not reader.start(): return
    cam = f'cam_{index}'; fc = 0

    while running:
        frame = reader.read_latest()
        if frame is None: time.sleep(0.001); continue
        Hh, Ww = frame.shape[:2]

        res = pose_model.track(frame, conf=CONF_POSE, persist=True, verbose=False, tracker=TRACKER)[0]
        ids = res.boxes.id if res.boxes is not None else None
        xyxys = res.boxes.xyxy.cpu().numpy() if res.boxes is not None else None

        if ids is not None and xyxys is not None:
            for i, tid in enumerate(ids):
                if tid is None: continue
                tid = int(tid.item()); x1,y1,x2,y2 = map(int, xyxys[i])
                cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
                gid = get_gid(cam, tid)
                if gid: cv2.putText(frame, f"GID:{gid}", (x1, max(0,y1-26)), 0, 0.6, (0,200,255), 2)
                cv2.putText(frame, f"ID:{tid}", (x1, max(0,y1-8)), 0, 0.6, (0,255,0), 2)

        fc += 1
        if ids is not None and xyxys is not None and (fc % REID_EVERY == 0):
            crops, tids = [], []
            for i, tid in enumerate(ids):
                if tid is None: continue
                tid = int(tid.item()); x1,y1,x2,y2 = map(int, xyxys[i])
                m=8; x1=max(0,x1-m); y1=max(0,y1-m); x2=min(Ww-1,x2+m); y2=min(Hh-1,y2+m)
                if (x2-x1)<60 or (y2-y1)<120: continue
                crop = frame[y1:y2, x1:x2]
                if crop.size == 0: continue
                if cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var() < 60: continue
                crops.append(crop); tids.append(tid)
            if crops:
                try:
                    with REID_LOCK: G, V = reid(crops)
                    if isinstance(G, np.ndarray) and len(G) > 0:
                        now_t = time.time()
                        for i, tid in enumerate(tids): tracks[cam][tid] = {'g': G[i], 'v': V[i], 'ts': now_t}
                        assign_batch_from_gallery(cam, tids, G, V)
                        match_cross(); cleanup_tracks(); cleanup_gallery()
                except Exception as e: print(f"[ERR] ReID {cam}: {repr(e)}")

        cv2.imshow(win, frame)
        if cv2.waitKey(1) & 0xFF == 27: running = False; break

    reader.stop(); print(f"[INFO] released cam {index}")

def main():
    global running
    try:
        t0=threading.Thread(target=process_cam,args=(1,'webcam_1'))
        t1=threading.Thread(target=process_cam,args=(2,'webcam_2'))
        t0.start(); t1.start(); print("[INFO] Nhấn Ctrl+C để dừng...")
        t0.join(); t1.join()
    except KeyboardInterrupt:
        print("\n[INFO] Đang dừng..."); running = False
        if 't0' in locals(): t0.join(timeout=1)
        if 't1' in locals(): t1.join(timeout=1)
    finally: cv2.destroyAllWindows(); print("[INFO] Đã dừng")

if __name__=='__main__':
    print("🚀 Test ReID 2 webcam | YOLOv8s-pose + OSNet + Gallery GID")
    try: main()
    except KeyboardInterrupt: print("\n[INFO] Dừng bởi người dùng"); running = False; cv2.destroyAllWindows()