# fusion.py
import time, numpy as np
from scipy.optimize import linear_sum_assignment
from threading import RLock
from app.communication.mqtt_client import MqttClient
from app.config.settings import MQTT_TOPIC_RAW, MQTT_TOPIC_GLOBAL, APP_MATCH_TH, FUSION_BUFFER_MS

def cosine_d(a,b):
    a = np.asarray(a, np.float32); b = np.asarray(b, np.float32)
    return float(1.0 - np.dot(a, b))

def aligned_d(v1, v2, H=8, penalty=0.02):
    if v1 is None or v2 is None: return 1.0
    C = np.clip(1.0 - (v1 @ v2.T), 0.0, 2.0)
    dp = np.full((H,H), 1e9, np.float32); dp[0,0] = C[0,0]
    for i in range(H):
        for j in range(H):
            if i==0 and j==0: continue
            a = dp[i-1,j] + C[i,j] + penalty if i>0 else 1e9
            b = dp[i,j-1] + C[i,j] + penalty if j>0 else 1e9
            c = dp[i-1,j-1] + C[i,j] if i>0 and j>0 else 1e9
            dp[i,j] = min(a, b, c)
    return float(dp[H-1,H-1])

def sim_comb(g1, v1, g2, v2, w_g=0.5, w_v=0.5):
    return w_g * cosine_d(g1, g2) + w_v * aligned_d(v1, v2)

class FusionService:
    def __init__(self):
        self.mqtt = MqttClient()
        self.gallery = {}  # {gid: {g, v, ts, cam}}
        self.local2global = {}  # {(cam, tid): gid}
        self.gid_members = {}  # {gid: {(cam, tid)}}
        self.gid_last = {}  # {gid: {cam, tid, t_ms}}
        self.gid_counter = 1
        self.gid_lock = RLock()  # Sửa thành Lock object
        self.state_lock = RLock()     # KHÓA TOÀN CỤC TRẠNG THÁI (mới)
        self.gid_last_assign = {}
        self.last_gid_by_cam = {}
        
        # Config từ test_reid.py đã hoạt động tốt
        self.TH_GAL = 0.80          # giữ nguyên
        self.MARGIN = 0.05          # giữ nguyên
        self.GID_LOCK_MS = 5000     # giữ nguyên
        self.CAM_REUSE_TH = 3.0     # tăng lên 3.0
        self.SAME_CAM_GID_HOLD_MS = 2000
        self.EMA = 0.7
        self.GALLERY_TTL = 180.0
        # Cho phép tái sử dụng GID nhanh giữa các camera khác nhau khi độ tương đồng mạnh
        self.CROSS_CAM_LOCK_MS = 400
        self.CROSS_CAM_STRONG_TH = 0.60
        # Nếu cực kỳ giống, buộc reuse ngay cả khi đang lock
        self.CROSS_CAM_FORCE_TH = 0.15
        # Debug flag (giảm log mặc định)
        self.debug = False
        # Hysteresis: yêu cầu X lần không match liên tiếp mới tạo GID mới
        self.NEW_GID_RETRY = 3
        self._miss_count = {}
        # Similarity cache nhẹ để giảm tính toán lặp (TTL tính theo ms)
        self._sim_cache = {}  # key: (gid, sig) -> (cost, t_ms)
        self.SIM_CACHE_TTL_MS = 800

    def now_ms(self):
        return int(time.time() * 1000)

    def get_gid(self, cam, tid):
        """Lấy GID của track ID trong camera"""
        with self.state_lock:
            return self.local2global.get((cam, tid))

    def set_gid(self, cam, tid, gid):
        with self.state_lock:
            old_gid = self.local2global.get((cam, tid))
            if old_gid == gid:
                # update last touch
                self.gid_last[gid] = {'cam': cam, 'tid': tid, 't_ms': self.now_ms()}
                return
            if old_gid:
                self.gid_members.get(old_gid, set()).discard((cam, tid))
                if not self.gid_members.get(old_gid):
                    self.gid_members.pop(old_gid, None)
                    self.gallery.pop(old_gid, None)
                    self.gid_last.pop(old_gid, None)
            self.local2global[(cam, tid)] = gid
            self.gid_members.setdefault(gid, set()).add((cam, tid))
            self.gid_last[gid] = {'cam': cam, 'tid': tid, 't_ms': self.now_ms()}

    def new_gid(self):
        with self.gid_lock:
            gid = self.gid_counter
            self.gid_counter += 1
            return gid

    def gid_in_use_recent(self, cam, gid, hold_ms=None):
        if hold_ms is None:
            hold_ms = self.SAME_CAM_GID_HOLD_MS
        tms = self.now_ms()
        with self.state_lock:
            for (c, t), g in self.local2global.items():
                if c == cam and g == gid:
                    last = self.gid_last.get(gid)
                    if last and (tms - last['t_ms']) <= hold_ms:
                        return True
        return False

    def assign_batch_from_gallery(self, cam, tids, G, V):
        """Gán GID từ gallery với logic 1-1 strict"""
        # Tắt toàn bộ print debug trong hàm nếu debug=False
        if not getattr(self, 'debug', False):
            def print(*args, **kwargs):
                return
        print(f"[DEBUG] assign_batch_from_gallery: cam={cam}, tids={tids}, G_len={len(G)}")
        tms = self.now_ms()
        claimed_gids, claimed_tids, cand = set(), set(), []
        with self.state_lock:
            # CHỐT 1: Track đã có GID → giữ nguyên
            for i, tid in enumerate(tids):
                existing_gid = self.get_gid(cam, tid)
                print(f"[DEBUG] Track {tid} existing_gid: {existing_gid}")
                
                if existing_gid is not None:
                    if existing_gid in self.gallery:
                        # Cập nhật gallery với EMA
                        old = np.asarray(self.gallery[existing_gid]['g'], dtype=np.float32)
                        new_feat = np.asarray(G[i], dtype=np.float32)
                        f = self.EMA * old + (1 - self.EMA) * new_feat
                        f /= (np.linalg.norm(f) + 1e-6)
                        self.gallery[existing_gid].update({
                            'g': f, 'v': V[i], 'ts': time.time(), 'cam': cam
                        })
                    claimed_tids.add(tid)
                    claimed_gids.add(existing_gid)
                    print(f"[DEBUG] Track {tid} keeping existing GID {existing_gid}")
                    continue
                
                # Tìm GID phù hợp từ gallery
                best_gid = None
                best_score = 1e9
                second_score = 1e9
                
                print(f"[DEBUG] Gallery size: {len(self.gallery)}")
                
                for gid, st in self.gallery.items():
                    if gid in claimed_gids: continue
                    
                    # SỬA: Kiểm tra GID đang active ở camera nào
                    active_in_current_cam = self.gid_in_use_recent(cam, gid)
                    
                    # Cho phép match nếu:
                    # 1. GID không active ở cam hiện tại (người đã rời cam)
                    # 2. Hoặc đây là cross-camera matching
                    if active_in_current_cam:
                        # GID đang được dùng bởi người khác trong cam này → skip
                        continue
                    
                    # Tính similarity
                    g_feat = np.asarray(G[i], dtype=np.float32)
                    v_feat = np.asarray(V[i], dtype=np.float32) if V[i] is not None else None
                    s = sim_comb(st['g'], st['v'], g_feat, v_feat)
                    
                    # DEBUG
                    cosine_dist = cosine_d(st['g'], g_feat)
                    aligned_dist = aligned_d(st['v'], v_feat) if st['v'] is not None and v_feat is not None else 1.0
                    
                    # Sử dụng threshold cross-camera (ít strict hơn)
                    need_th = 3.0  # cho phép similarity cao tới 3.0 cho cross-cam
                    need_margin = 0.01  # giảm margin xuống tối thiểu
                    
                    print(f"[DEBUG] GID {gid}: s={s:.3f} (cosine={cosine_dist:.3f}, aligned={aligned_dist:.3f}), need_th={need_th:.3f}, active_in_cam={active_in_current_cam}")
                    
                    if s <= need_th:
                        if s < best_score:
                            second_score = best_score
                            best_score = s
                            best_gid = gid
                        elif s < second_score:
                            second_score = s
                
                print(f"[DEBUG] Best match: gid={best_gid}, score={best_score:.3f}, second={second_score:.3f}")
                
                # Kiểm tra margin; không chặn bởi lock ở đây (xử lý lock khi gán)
                if (best_gid is not None and 
                    (max(second_score, 1e9) - best_score) >= need_margin and
                    best_gid not in claimed_gids):
                    cand.append((tids[i], i, best_gid, best_score, second_score))
                    print(f"[DEBUG] Added to candidates: tid={tids[i]}, gid={best_gid}")
        
        print(f"[DEBUG] Candidates: {len(cand)}")
        
        # Gán GID theo thứ tự ưu tiên
        for tid, i, bgid, bs, sec in cand:
            if tid in claimed_tids: continue
            
            print(f"[DEBUG] Processing candidate: tid={tid}, bgid={bgid}, bs={bs:.3f}")
            
            ok = False
            if bgid is not None:
                lock = self.gid_last.get(bgid)
                tms = self.now_ms()
                lock_expired = not lock or (tms - lock['t_ms']) >= self.GID_LOCK_MS

                # Nới lỏng cho cross-cam: nếu GID đang lock ở cam khác nhưng điểm số mạnh
                cross_cam_ok = False
                if lock and lock.get('cam') != cam:
                    if bs <= self.CROSS_CAM_STRONG_TH or (tms - lock['t_ms']) >= self.CROSS_CAM_LOCK_MS:
                        cross_cam_ok = True

                # Cho phép ép reuse nếu độ giống cực mạnh từ cam khác
                force_cross = lock and lock.get('cam') != cam and bs <= self.CROSS_CAM_FORCE_TH
                can_use = (bgid not in claimed_gids) and (lock_expired or cross_cam_ok or force_cross)
                print(f"[DEBUG] bgid={bgid} claimed={bgid in claimed_gids}, lock_expired={lock_expired}, cross_cam_ok={cross_cam_ok}, force_cross={force_cross}")

                if can_use:
                    self.set_gid(cam, tid, bgid)
                    claimed_gids.add(bgid)
                    claimed_tids.add(tid)
                    ok = True
                    print(f"[DEBUG] SUCCESS: Assigned GID {bgid} to tid {tid}")
                else:
                    print(f"[DEBUG] FAIL: bgid={bgid} rejected")
            
            if not ok:
                # Hysteresis: đợi vài khung trước khi tạo GID mới để tránh lệch tạm thời
                key = (cam, tid)
                self._miss_count[key] = self._miss_count.get(key, 0) + 1
                if self._miss_count[key] >= self.NEW_GID_RETRY:
                    gid = self.new_gid()
                    self.set_gid(cam, tid, gid)
                    self.gallery[gid] = {
                        'g': np.asarray(G[i], dtype=np.float32), 
                        'v': np.asarray(V[i], dtype=np.float32) if V[i] is not None else None, 
                        'ts': time.time(), 
                        'cam': cam
                    }
                    claimed_tids.add(tid)
                    self._miss_count.pop(key, None)
                    print(f"[DEBUG] Created new GID {gid} for tid {tid}")
                else:
                    print(f"[DEBUG] Defer new GID for tid {tid}, miss={self._miss_count[key]}/{self.NEW_GID_RETRY}")
        
        # SỬA LỖI: Tạo GID mới cho tất cả track chưa có GID (có hysteresis)
        for i, tid in enumerate(tids):
            if tid not in claimed_tids:
                key = (cam, tid)
                self._miss_count[key] = self._miss_count.get(key, 0) + 1
                if self._miss_count[key] >= self.NEW_GID_RETRY:
                    gid = self.new_gid()
                    self.set_gid(cam, tid, gid)
                    self.gallery[gid] = {
                        'g': np.asarray(G[i], dtype=np.float32), 
                        'v': np.asarray(V[i], dtype=np.float32) if V[i] is not None else None, 
                        'ts': time.time(), 
                        'cam': cam
                    }
                    print(f"[DEBUG] Created new GID {gid} for unclaimed tid {tid}")
                    self._miss_count.pop(key, None)
                else:
                    print(f"[DEBUG] Defer new GID for unclaimed tid {tid}, miss={self._miss_count[key]}/{self.NEW_GID_RETRY}")
        
        print(f"[DEBUG] Final assignments: {[(tid, self.get_gid(cam, tid)) for tid in tids]}")

    def _cost(self, g1, v1, g2, v2):
        """Chi phí ghép cặp (càng thấp càng tốt). Dựa trên sim_comb hiện có."""
        return sim_comb(g1, v1, g2, v2, w_g=0.5, w_v=0.5)

    def _feat_signature(self, vec, take=12):
        """Tạo chữ ký gọn cho feature để cache (ổn định với L2-norm)."""
        a = np.asarray(vec, dtype=np.float32)
        if a.ndim != 1:
            a = a.reshape(-1)
        k = min(take, a.shape[0])
        return tuple((a[:k] * 1000).round().astype(np.int32).tolist())

    def _temporal_adjust(self, gid, cam, base_cost):
        """Điều chỉnh chi phí theo tính hợp lý thời gian-chéo camera (nhẹ)."""
        last = self.gid_last.get(gid)
        if not last:
            return base_cost
        elapsed_ms = self.now_ms() - last['t_ms']
        # Nếu vừa thấy ở cam khác rất gần thời gian, giảm cost nhẹ để khuyến khích nối tiếp
        if last.get('cam') != cam and elapsed_ms <= 2000:
            return max(0.0, base_cost - 0.05)
        # Nếu quá lâu, tăng cost nhẹ để thận trọng
        if elapsed_ms > 30000:
            return base_cost + 0.05
        return base_cost

    def assign_batch_from_gallery_hungarian(self, cam, tids, G, V):
        """Gán GID theo lô sử dụng Hungarian cho tối ưu toàn cục trong một frame/camera.

        Bảo toàn các ràng buộc đang có: EMA cập nhật, GID lock, cross-cam reuse, hysteresis.
        """
        if not tids:
            return
        # Tắt debug cục bộ nếu self.debug=False
        if not getattr(self, 'debug', False):
            def print(*args, **kwargs):
                return

        tms = self.now_ms()
        claimed_tids, claimed_gids = set(), set()

        with self.state_lock:
            # 1) Giữ nguyên các track đã có GID và cập nhật EMA
            for i, tid in enumerate(tids):
                existing_gid = self.get_gid(cam, tid)
                if existing_gid is not None and existing_gid in self.gallery:
                    old = np.asarray(self.gallery[existing_gid]['g'], dtype=np.float32)
                    new_feat = np.asarray(G[i], dtype=np.float32)
                    f = self.EMA * old + (1.0 - self.EMA) * new_feat
                    f /= (np.linalg.norm(f) + 1e-6)
                    self.gallery[existing_gid].update({
                        'g': f,
                        'v': V[i],
                        'ts': time.time(),
                        'cam': cam
                    })
                    claimed_tids.add(tid)
                    claimed_gids.add(existing_gid)

            # 2) Ứng viên GID khả dụng (không active ở cam hiện tại)
            candidate_gids = []
            for gid, st in self.gallery.items():
                if gid in claimed_gids:
                    continue
                if self.gid_in_use_recent(cam, gid):
                    continue
                candidate_gids.append(gid)

            # 3) Lập cost matrix cho các tid chưa claim
            det_idx = [i for i, tid in enumerate(tids) if tid not in claimed_tids]
            if not det_idx:
                return

            if len(candidate_gids) == 0:
                # Fallback: hysteresis tạo GID mới như logic cũ
                for i in det_idx:
                    key = (cam, tids[i])
                    self._miss_count[key] = self._miss_count.get(key, 0) + 1
                    if self._miss_count[key] >= self.NEW_GID_RETRY:
                        gid = self.new_gid()
                        self.set_gid(cam, tids[i], gid)
                        self.gallery[gid] = {
                            'g': np.asarray(G[i], dtype=np.float32),
                            'v': np.asarray(V[i], dtype=np.float32) if V[i] is not None else None,
                            'ts': time.time(),
                            'cam': cam
                        }
                        self._miss_count.pop(key, None)
                return

            cost = np.full((len(det_idx), len(candidate_gids)), 2.0, dtype=np.float32)
            for r, i in enumerate(det_idx):
                g_feat = np.asarray(G[i], dtype=np.float32)
                v_feat = np.asarray(V[i], dtype=np.float32) if V[i] is not None else None
                for c, gid in enumerate(candidate_gids):
                    st = self.gallery[gid]
                    # Cache theo (gid, chữ ký g)
                    sig = self._feat_signature(g_feat)
                    cache_key = (gid, sig)
                    cached = self._sim_cache.get(cache_key)
                    now_ms = self.now_ms()
                    if cached and (now_ms - cached[1]) <= self.SIM_CACHE_TTL_MS:
                        base = cached[0]
                    else:
                        base = self._cost(st['g'], st['v'], g_feat, v_feat)
                        self._sim_cache[cache_key] = (base, now_ms)
                    # Temporal điều chỉnh nhẹ
                    cost[r, c] = self._temporal_adjust(gid, cam, float(base))

            # 4) Hungarian tối ưu
            rows, cols = linear_sum_assignment(cost)

            # 5) Áp dụng threshold và kiểm tra lock/cross-cam
            need_th = 3.0  # tương thích logic cũ
            for r, c in zip(rows, cols):
                i = det_idx[r]
                tid = tids[i]
                gid = candidate_gids[c]
                bs = float(cost[r, c])

                lock = self.gid_last.get(gid)
                lock_expired = not lock or (tms - lock['t_ms']) >= self.GID_LOCK_MS
                cross_cam_ok = False
                if lock and lock.get('cam') != cam:
                    if bs <= self.CROSS_CAM_STRONG_TH or (tms - lock['t_ms']) >= self.CROSS_CAM_LOCK_MS:
                        cross_cam_ok = True
                force_cross = lock and lock.get('cam') != cam and bs <= self.CROSS_CAM_FORCE_TH
                can_use = (gid not in claimed_gids) and (lock_expired or cross_cam_ok or force_cross)

                if can_use and bs <= need_th:
                    self.set_gid(cam, tid, gid)
                    claimed_gids.add(gid)
                else:
                    # Hysteresis tạo GID mới
                    key = (cam, tid)
                    self._miss_count[key] = self._miss_count.get(key, 0) + 1
                    if self._miss_count[key] >= self.NEW_GID_RETRY:
                        new_gid = self.new_gid()
                        self.set_gid(cam, tid, new_gid)
                        self.gallery[new_gid] = {
                            'g': np.asarray(G[i], dtype=np.float32),
                            'v': np.asarray(V[i], dtype=np.float32) if V[i] is not None else None,
                            'ts': time.time(),
                            'cam': cam
                        }
                        self._miss_count.pop(key, None)

    def cleanup_gallery(self):
        """Dọn dẹp gallery cũ"""
        now = time.time()
        with self.state_lock:
            to_remove = [gid for gid, st in self.gallery.items() if now - st['ts'] > self.GALLERY_TTL]
            for gid in to_remove:
                self.gallery.pop(gid, None)
                self.gid_members.pop(gid, None)
                self.gid_last.pop(gid, None)

    def step(self):
        """Xử lý step chính của fusion service"""
        # Có thể để trống hoặc thêm logic xử lý định kỳ
        pass
        
    def process(self, data):
        """Xử lý data từ camera"""
        cam = data['cam']
        tids = data.get('tids', [])
        G = data.get('G', [])
        V = data.get('V', [])
        
        if not tids:
            return
        
        # KHÔNG khóa ở đây; các hàm bên trong đã tự khóa
        # Sử dụng Hungarian-based assignment để tối ưu toàn cục
        self.assign_batch_from_gallery_hungarian(cam, tids, G, V)
        self.cleanup_gallery()
        
        # Gửi MQTT
        for tid in tids:
            gid = self.get_gid(cam, tid)
            if gid:
                self.mqtt.publish(MQTT_TOPIC_GLOBAL, {
                    'cam': cam,
                    'tid': tid,
                    'gid': gid,
                    'ts': time.time()
                })
