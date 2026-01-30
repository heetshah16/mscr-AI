import json
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

# =========================
# EDIT THESE
VIDEO_PATH = "input.mp4"                 # path to video
OUTPUT_JSON = "roi_config.json"          # where to save config
AUTO_PROPOSE = True                      # True = try model proposal
SEG_WEIGHTS = "yolov8n-seg.pt"           # or yolov8s-seg.pt for better quality
SEG_CONF = 0.25                          # try 0.15 if it finds nothing
CONVEYOR_DIR = "left_to_right"           # "left_to_right" or "right_to_left"
# =========================

WINDOW = "Auto ROI (Truck) + Entry Line"
COCO_TRUCK_CLASS_ID = 7  # COCO "truck" in Ultralytics


def mask_to_polygon(mask: np.ndarray, min_area: int = 4000) -> list:
    """Convert binary mask -> simplified polygon from largest contour."""
    mask_u8 = (mask.astype(np.uint8) * 255)
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    cnt = max(contours, key=cv2.contourArea)
    if cv2.contourArea(cnt) < min_area:
        return []
    peri = cv2.arcLength(cnt, True)
    approx = cv2.approxPolyDP(cnt, 0.01 * peri, True)
    poly = [(int(p[0][0]), int(p[0][1])) for p in approx]
    return poly if len(poly) >= 3 else []


def propose_truck_roi_and_line(frame, seg_model, conf=0.25, conveyor_dir="left_to_right"):
    roi_poly = []
    entry_line = None

    res = seg_model.predict(frame, conf=conf, verbose=False)[0]
    if res.masks is None or res.boxes is None:
        return roi_poly, entry_line

    boxes = res.boxes
    masks = res.masks

    cls = boxes.cls.cpu().numpy().astype(int)
    confs = boxes.conf.cpu().numpy()
    xyxy = boxes.xyxy.cpu().numpy()
    mask_data = masks.data.cpu().numpy()  # (N,H,W)

    idxs = np.where(cls == COCO_TRUCK_CLASS_ID)[0]
    if len(idxs) == 0:
        return roi_poly, entry_line

    best_i = idxs[int(np.argmax(confs[idxs]))]
    mask = (mask_data[best_i] > 0.5).astype(np.uint8)
    roi_poly = mask_to_polygon(mask)

    x1, y1, x2, y2 = xyxy[best_i]
    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

    if conveyor_dir == "left_to_right":
        entry_line = ((x1, y1), (x1, y2))
    else:
        entry_line = ((x2, y1), (x2, y2))

    return roi_poly, entry_line


def main():
    video_path = str(Path(VIDEO_PATH).expanduser())
    out_path = Path(OUTPUT_JSON).expanduser().resolve()

    print("Video:", video_path, flush=True)
    print("Will save to:", out_path, flush=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise RuntimeError("Could not read first frame from video.")

    h, w = frame.shape[:2]

    roi_points = []
    roi_done = False
    line_points = []
    mode = "roi"  # "roi" or "line"
    seg_model = None

    # Auto-propose on load
    if AUTO_PROPOSE:
        seg_model = YOLO(SEG_WEIGHTS)
        proposed_roi, proposed_line = propose_truck_roi_and_line(
            frame, seg_model, conf=SEG_CONF, conveyor_dir=CONVEYOR_DIR
        )
        if proposed_roi:
            roi_points = proposed_roi
            roi_done = True
            print(f"Auto ROI proposed: {len(roi_points)} points", flush=True)
        else:
            print("Auto ROI: no truck mask found. You can draw manually.", flush=True)

        if proposed_line:
            line_points = [proposed_line[0], proposed_line[1]]
            mode = "line"
            print("Auto entry line proposed.", flush=True)

    draw = frame.copy()

    def redraw():
        nonlocal draw
        draw = frame.copy()

        # ROI polygon
        if roi_points:
            for p in roi_points:
                cv2.circle(draw, p, 5, (0, 255, 0), -1)
            for i in range(1, len(roi_points)):
                cv2.line(draw, roi_points[i - 1], roi_points[i], (0, 255, 0), 2)
            if roi_done and len(roi_points) >= 3:
                cv2.line(draw, roi_points[-1], roi_points[0], (0, 255, 0), 2)

        # Entry line
        if line_points:
            for p in line_points:
                cv2.circle(draw, p, 5, (255, 255, 0), -1)
            if len(line_points) == 2:
                cv2.line(draw, line_points[0], line_points[1], (255, 255, 0), 3)

        info1 = f"Mode: {mode.upper()} | ROI pts: {len(roi_points)} (done={roi_done}) | Line pts: {len(line_points)}"
        info2 = "Keys: A=auto | P=finish ROI | L=line mode | S=save | R=reset | Q=quit"
        info3 = "Mouse: click points. ROI needs >=3 pts + press P. Line needs 2 pts."
        cv2.putText(draw, info1, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (40, 40, 255), 2)
        cv2.putText(draw, info2, (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (40, 40, 255), 2)
        cv2.putText(draw, info3, (15, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (40, 40, 255), 2)

    def on_mouse(event, x, y, flags, param):
        nonlocal roi_done
        if event != cv2.EVENT_LBUTTONDOWN:
            return

        if mode == "roi":
            if roi_done:
                return
            roi_points.append((x, y))
        else:
            if len(line_points) >= 2:
                return
            line_points.append((x, y))

        redraw()

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, min(1280, w), min(720, h))
    cv2.setMouseCallback(WINDOW, on_mouse)
    redraw()

    while True:
        cv2.imshow(WINDOW, draw)
        k = cv2.waitKey(10) & 0xFF

        if k in (ord("q"), ord("Q"), 27):
            break

        elif k in (ord("a"), ord("A")):
            if seg_model is None:
                seg_model = YOLO(SEG_WEIGHTS)
            proposed_roi, proposed_line = propose_truck_roi_and_line(
                frame, seg_model, conf=SEG_CONF, conveyor_dir=CONVEYOR_DIR
            )
            if proposed_roi:
                roi_points[:] = proposed_roi
                roi_done = True
                print(f"Auto ROI proposed: {len(roi_points)} points", flush=True)
            else:
                print("Auto ROI: still no truck mask found.", flush=True)

            if proposed_line:
                line_points[:] = [proposed_line[0], proposed_line[1]]
            redraw()

        elif k in (ord("p"), ord("P")):
            if len(roi_points) >= 3:
                roi_done = True
            redraw()

        elif k in (ord("l"), ord("L")):
            mode = "line"
            redraw()

        elif k in (ord("r"), ord("R")):
            roi_points.clear()
            line_points.clear()
            roi_done = False
            mode = "roi"
            redraw()

        elif k in (ord("s"), ord("S")):
            if not roi_done or len(roi_points) < 3:
                print("❌ NOT SAVED: ROI not finished (press P after 3+ points).", flush=True)
                continue
            if len(line_points) != 2:
                print("❌ NOT SAVED: Entry line not set (need 2 points).", flush=True)
                continue

            payload = {
                "frame_size": {"width": w, "height": h},
                "truck_roi_polygon": roi_points,
                "entry_line": {"p1": line_points[0], "p2": line_points[1]},
                "conveyor_dir": CONVEYOR_DIR,
                "notes": "Auto ROI uses YOLO seg 'truck' mask; adjust manually if needed."
            }

            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(payload, indent=2))
            print("✅ SAVED CONFIG ->", out_path, flush=True)

            confirm = draw.copy()
            cv2.putText(confirm, "SAVED!", (30, 140), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 255, 0), 5)
            cv2.imshow(WINDOW, confirm)
            cv2.waitKey(600)
            redraw()

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
