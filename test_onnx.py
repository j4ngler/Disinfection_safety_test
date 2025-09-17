import os
import time
import cv2
import threading
import queue
import numpy as np
import argparse
import onnxruntime as ort

# Cấu hình thư mục Ultralytics (không bắt buộc khi dùng onnxruntime, nhưng giữ cho nhất quán môi trường)
os.environ.setdefault('ULTRALYTICS_CONFIG_DIR', os.path.join(os.getcwd(), 'tmp', 'Ultralytics'))
try:
    os.makedirs(os.environ['ULTRALYTICS_CONFIG_DIR'], exist_ok=True)
except Exception:
    pass

# Hàng đợi frame giữa các luồng
frame_queue = queue.Queue(maxsize=5)
stop_event = threading.Event()


def _open_camera():
    backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
    try:
        preferred = int(os.getenv('USB_CAM_INDEX', '1'))
    except Exception:
        preferred = 1
    indices = [preferred, 0, 2, 3]
    tried = set()
    for idx in indices:
        if idx in tried:
            continue
        tried.add(idx)
        for be in backends:
            cap = cv2.VideoCapture(idx, be)
            if cap is not None and cap.isOpened():
                be_name = 'DSHOW' if be == cv2.CAP_DSHOW else ('MSMF' if be == cv2.CAP_MSMF else 'ANY')
                print(f"[INFO] Opened camera index={idx} backend={be_name}")
                try:
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                except Exception:
                    pass
                return cap
            try:
                cap.release()
            except Exception:
                pass
    return None


def read_frames():
    cap = _open_camera()
    if cap is None:
        print("[ERROR] Không mở được camera (thử các index 0..3). Sẽ thử lại...")
    retry_backoff = 0.5
    while not stop_event.is_set():
        if cap is None or not cap.isOpened():
            time.sleep(retry_backoff)
            retry_backoff = min(retry_backoff * 2.0, 5.0)
            cap = _open_camera()
            continue
        ret, frame = cap.read()
        if not ret or frame is None or getattr(frame, 'size', 0) == 0:
            cv2.waitKey(1)
            time.sleep(0.01)
            continue
        try:
            frame = cv2.resize(frame, (1280, 720))
        except Exception:
            continue
        if not frame_queue.full():
            frame_queue.put(frame)
    cap.release()


# Tiền xử lý cho ONNX: BGR->RGB, resize, letterbox đơn giản, normalize 0-1, NCHW

def letterbox(im, new_shape=(640, 640), color=(114, 114, 114)):
    shape = im.shape[:2]  # h, w
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    new_unpad = (int(round(shape[1] * r)), int(round(shape[0] * r)))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
    dw /= 2
    dh /= 2
    if shape[::-1] != new_unpad:
        im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return im, r, (dw, dh)


def preprocess(frame, input_size):
    img, r, (dw, dh) = letterbox(frame, input_size)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))
    img = np.expand_dims(img, 0)
    return img, r, dw, dh


# Hậu xử lý YOLO: decode output dạng (num, 6) hoặc (bs, num, 85) tuỳ export

def nms_boxes(boxes, scores, iou_threshold=0.45):
    idxs = cv2.dnn.NMSBoxes(
        bboxes=boxes.tolist(),
        scores=scores.tolist(),
        score_threshold=0.0,
        nms_threshold=iou_threshold
    )
    if len(idxs) == 0:
        return []
    if isinstance(idxs, tuple) or isinstance(idxs, list):
        idxs = np.array(idxs).reshape(-1)
    return idxs.reshape(-1).tolist()


def postprocess(onnx_outputs, img_shape, ratio, dw, dh, conf_thres=0.25, iou_thres=0.45):
    pred = onnx_outputs[0]
    if pred.ndim == 3:
        pred = pred[0]
    # Hỗ trợ hai dạng: (N, 6) [x1,y1,x2,y2,conf,cls] hoặc (N, 85)
    if pred.shape[-1] == 6:
        boxes = pred[:, :4]
        scores = pred[:, 4]
        classes = pred[:, 5].astype(np.int32)
    else:
        boxes = pred[:, :4]
        cls_scores = pred[:, 5:]
        classes = np.argmax(cls_scores, axis=1)
        scores = pred[:, 4] * cls_scores[np.arange(cls_scores.shape[0]), classes]

    mask = scores >= conf_thres
    boxes, scores, classes = boxes[mask], scores[mask], classes[mask]

    # Chuyển từ xywh hoặc xyxy? Phần lớn export ra xyxy; nếu là xywh thì cần đổi.
    # Thử đoán: nếu x2<x1 hoặc y2<y1 ở phần lớn phần tử => có thể là xywh.
    if np.mean((boxes[:, 2] - boxes[:, 0]) < 0) > 0.5:
        # xywh -> xyxy
        x, y, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        boxes = np.stack([x - w / 2, y - h / 2, x + w / 2, y + h / 2], axis=1)

    # Scale về ảnh gốc
    boxes[:, [0, 2]] -= dw
    boxes[:, [1, 3]] -= dh
    boxes /= ratio

    # Clip
    h, w = img_shape[:2]
    boxes[:, 0] = np.clip(boxes[:, 0], 0, w - 1)
    boxes[:, 1] = np.clip(boxes[:, 1], 0, h - 1)
    boxes[:, 2] = np.clip(boxes[:, 2], 0, w - 1)
    boxes[:, 3] = np.clip(boxes[:, 3], 0, h - 1)

    # NMS
    bboxes_xywh = np.column_stack([
        boxes[:, 0],
        boxes[:, 1],
        boxes[:, 2] - boxes[:, 0],
        boxes[:, 3] - boxes[:, 1]
    ])
    keep = nms_boxes(bboxes_xywh, scores, iou_threshold=iou_thres)
    if len(keep) == 0:
        return []
    return [(boxes[i], scores[i], int(classes[i])) for i in keep]


def draw_detections(frame, detections, class_names=None):
    for box, score, cls in detections:
        x1, y1, x2, y2 = map(int, box)
        label = str(cls)
        if class_names is not None and 0 <= cls < len(class_names):
            label = class_names[cls]
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"{label} {score:.2f}", (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return frame


def parse_args():
    parser = argparse.ArgumentParser(description='Test ONNX YOLO trên webcam')
    parser.add_argument('--onnx', type=str, required=True, help='Đường dẫn mô hình .onnx')
    parser.add_argument('--input-size', type=int, nargs='+', default=[640, 640], help='Kích thước input (w h)')
    parser.add_argument('--conf', type=float, default=0.25, help='Ngưỡng confidence')
    parser.add_argument('--iou', type=float, default=0.45, help='Ngưỡng NMS IOU')
    parser.add_argument('--providers', type=str, default='', help='Danh sách providers, ví dụ: CUDAExecutionProvider,CPUExecutionProvider')
    parser.add_argument('--classes', type=str, default='', help='Danh sách class names, phân tách bằng dấu phẩy')
    return parser.parse_args()


def main():
    args = parse_args()

    input_size = args.input_size
    if isinstance(input_size, list) and len(input_size) == 1:
        input_size = input_size[0]

    providers = None
    if args.providers:
        providers = [p.strip() for p in args.providers.split(',') if p.strip()]
    else:
        # Mặc định: dùng CUDA nếu có, rơi về CPU
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']

    session = ort.InferenceSession(args.onnx, providers=providers)
    input_name = session.get_inputs()[0].name

    class_names = None
    if args.classes:
        class_names = [c.strip() for c in args.classes.split(',')]

    def detect_and_display():
        while not stop_event.is_set():
            if not frame_queue.empty():
                frame = frame_queue.get()
                img, r, dw, dh = preprocess(frame, input_size)
                outputs = session.run(None, {input_name: img})
                dets = postprocess(outputs, frame.shape, r, dw, dh, conf_thres=args.conf, iou_thres=args.iou)
                annotated = draw_detections(frame.copy(), dets, class_names)
                cv2.imshow("ONNX YOLO", annotated)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    stop_event.set()
                    break
            else:
                time.sleep(0.01)
        cv2.destroyAllWindows()

    reader_thread = threading.Thread(target=read_frames)
    detector_thread = threading.Thread(target=detect_and_display)
    reader_thread.start()
    detector_thread.start()
    reader_thread.join()
    detector_thread.join()


if __name__ == '__main__':
    main()
