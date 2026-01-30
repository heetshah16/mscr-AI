import json
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, Optional, Tuple, List

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

# =========================
# EDIT THESE
VIDEO_PATH = "input.mp4"
CONFIG_JSON = "roi_config.json"

YOLO_WEIGHTS = "yolov8s.pt"
CONF_THRESH = 0.30
IOU_THRESH = 0.55

MIN_INSIDE_FRAMES = 6
MIN_TRACK_AGE = 4
STRIDE = 1

# Stabilization settings (ORB feature matching)
STAB_ORB_FEATURES = 2500
STAB_MAX_MATCHES = 120
STAB_RANSAC_REPROJ_THRESH = 3.0
STAB_SMOOTH_ALPHA = 0.7

# Crossing robustness
CROSS_EPS_PX = 2.0             # ignore sign flips within +/- this range (noise)
USE_DIRECTION_GATING = False   # set True to enforce conveyor direction at crossing
CONVEYOR_DIR = "left_to_right" # only used if USE_DIRECTION_GATING=True

# Counting point
USE_BOTTOM_CENTER_POINT = False  # True often helps (boxes on belt): use bottom-center instead of centroid

OUTPUT_VIDEO = "output_stabilized_annotated.mp4"
OUTPUT_CSV = "events.csv"

# Overlay toggles
DRAW_TRACK_IDS = True
DRAW_CONF = True
DRAW_TRUCK_ROI_AND_LINE = True
DEBUG_DRAW_STATE_TEXT = False     # shows s/inside/streak to debug counting
# =========================


@dataclass
class TrackState:
    last_signed: Optional[float] = None
    last_center: Optional[Tuple[float, float]] = None
    crossed: bool = False
    inside_streak: int = 0
    counted: bool = False
    first_seen_frame: int = 0


def signed_side_of_line(p: Tuple[float, float], a: Tuple[int, int], b: Tuple[int, int]) -> float:
    px, py = p
    ax, ay = a
    bx, by = b
    return (bx - ax) * (py - ay) - (by - ay) * (px - ax)


def point_in_polygon(pt: Tuple[float, float], polygon: np.ndarray) -> bool:
    return cv2.pointPolygonTest(polygon, pt, False) >= 0


def draw_count_hud(frame, total_count: int, fps: float):
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (360, 95), (0, 0, 0), -1)
    frame[:] = cv2.addWeighted(overlay, 0.35, frame, 0.65, 0)

    cv2.putText(frame, f"Total Loaded: {total_count}", (20, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)
    cv2.putText(frame, f"FPS: {fps:.1f}", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)


def draw_truck_roi_and_line(frame, roi_poly: np.ndarray, line_p1: Tuple[int, int], line_p2: Tuple[int, int]):
    cv2.polylines(frame, [roi_poly.astype(np.int32)], isClosed=True, color=(0, 255, 0), thickness=2)
    cv2.line(frame, line_p1, line_p2, (255, 255, 0), 3)
    cv2.putText(frame, "ENTRY LINE", (line_p1[0] + 10, max(30, line_p1[1] - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)


class FrameStabilizer:
    """
    Stabilizes frames to the first frame using ORB + affine transform.
    Good for pan/tilt/small zoom. Can struggle with strong parallax.
    """
    def __init__(self, ref_frame_bgr: np.ndarray):
        self.ref = ref_frame_bgr
        self.h, self.w = ref_frame_bgr.shape[:2]

        self.orb = cv2.ORB_create(nfeatures=STAB_ORB_FEATURES)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

        self.ref_gray = cv2.cvtColor(self.ref, cv2.COLOR_BGR2GRAY)
        self.kp_ref, self.des_ref = self.orb.detectAndCompute(self.ref_gray, None)

        self.M_last = np.array([[1, 0, 0],
                                [0, 1, 0]], dtype=np.float32)
        self.M_smooth = self.M_last.copy()

    def estimate_transform(self, frame_bgr: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        kp, des = self.orb.detectAndCompute(gray, None)

        if des is None or self.des_ref is None or len(kp) < 10 or len(self.kp_ref) < 10:
            return self.M_last

        matches = self.matcher.match(des, self.des_ref)
        if not matches:
            return self.M_last

        matches = sorted(matches, key=lambda m: m.distance)[:STAB_MAX_MATCHES]
        pts_src = np.float32([kp[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
        pts_dst = np.float32([self.kp_ref[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

        M, _ = cv2.estimateAffinePartial2D(
            pts_src, pts_dst, method=cv2.RANSAC, ransacReprojThreshold=STAB_RANSAC_REPROJ_THRESH
        )
        if M is None:
            return self.M_last

        self.M_last = M.astype(np.float32)
        return self.M_last

    def smooth_transform(self, M: np.ndarray) -> np.ndarray:
        a = STAB_SMOOTH_ALPHA
        self.M_smooth = a * self.M_smooth + (1 - a) * M
        return self.M_smooth

    def stabilize(self, frame_bgr: np.ndarray) -> np.ndarray:
        M = self.estimate_transform(frame_bgr)
        M = self.smooth_transform(M)
        return cv2.warpAffine(frame_bgr, M, (self.w, self.h), flags=cv2.INTER_LINEAR)


def direction_ok_from_motion(prev_center: Tuple[float, float], curr_center: Tuple[float, float]) -> bool:
    if not USE_DIRECTION_GATING:
        return True
    vx = curr_center[0] - prev_center[0]
    if CONVEYOR_DIR == "left_to_right":
        return vx > 0
    return vx < 0


def main():
    video_path = str(Path(VIDEO_PATH).expanduser())
    config_path = Path(CONFIG_JSON).expanduser().resolve()

    print("Video:", video_path, flush=True)
    print("Config:", config_path, flush=True)

    cfg = json.loads(config_path.read_text())
    roi_points = cfg["truck_roi_polygon"]
    line_p1 = tuple(map(int, cfg["entry_line"]["p1"]))
    line_p2 = tuple(map(int, cfg["entry_line"]["p2"]))

    roi_poly = np.array(roi_points, dtype=np.float32)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("Could not open input video.")

    in_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    ok, ref_frame = cap.read()
    if not ok or ref_frame is None:
        raise RuntimeError("Could not read first frame for stabilization reference.")

    h, w = ref_frame.shape[:2]
    stabilizer = FrameStabilizer(ref_frame)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, in_fps / max(1, STRIDE), (w, h))

    model = YOLO(YOLO_WEIGHTS)

    tracks: Dict[int, TrackState] = {}
    events: List[dict] = []
    total_count = 0

    frame_idx = 1
    proc_idx = 0

    pending = [(frame_idx, ref_frame)]

    while True:
        if pending:
            frame_idx, frame = pending.pop(0)
        else:
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1

        if (frame_idx - 1) % max(1, STRIDE) != 0:
            continue
        proc_idx += 1

        frame_stab = stabilizer.stabilize(frame)

        if DRAW_TRUCK_ROI_AND_LINE:
            draw_truck_roi_and_line(frame_stab, roi_poly, line_p1, line_p2)

        fps_est = in_fps / max(1, STRIDE)
        draw_count_hud(frame_stab, total_count, fps_est)

        results = model.track(
            frame_stab,
            persist=True,
            tracker="bytetrack.yaml",
            conf=CONF_THRESH,
            iou=IOU_THRESH,
            verbose=False,
        )

        r = results[0]
        boxes = r.boxes

        if boxes is not None and boxes.id is not None:
            ids = boxes.id.cpu().numpy().astype(int)
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            clss = boxes.cls.cpu().numpy().astype(int)

            for i, tid in enumerate(ids):
                x1, y1, x2, y2 = xyxy[i]

                if USE_BOTTOM_CENTER_POINT:
                    px = float((x1 + x2) / 2.0)
                    py = float(y2)
                else:
                    px = float((x1 + x2) / 2.0)
                    py = float((y1 + y2) / 2.0)

                point = (px, py)
                inside = point_in_polygon(point, roi_poly)

                if tid not in tracks:
                    tracks[tid] = TrackState(first_seen_frame=proc_idx)
                st = tracks[tid]

                age = proc_idx - st.first_seen_frame + 1

                s = signed_side_of_line(point, line_p1, line_p2)
                crossed_now = False

                if st.last_signed is not None and st.last_center is not None:
                    prev = st.last_signed
                    sign_flip = ((prev > CROSS_EPS_PX and s < -CROSS_EPS_PX) or
                                 (prev < -CROSS_EPS_PX and s > CROSS_EPS_PX))
                    if sign_flip:
                        crossed_now = direction_ok_from_motion(st.last_center, (px, py))

                if crossed_now and not st.crossed and not st.counted and age >= MIN_TRACK_AGE:
                    st.crossed = True
                    st.inside_streak = 0

                if st.crossed and not st.counted:
                    if inside:
                        st.inside_streak += 1
                    else:
                        st.inside_streak = max(0, st.inside_streak - 1)

                    if st.inside_streak >= MIN_INSIDE_FRAMES:
                        st.counted = True
                        total_count += 1
                        t_seconds = (frame_idx - 1) / in_fps
                        events.append({
                            "frame": frame_idx,
                            "time_sec": round(t_seconds, 3),
                            "track_id": tid,
                            "class_id": int(clss[i]),
                            "confidence": float(confs[i]),
                            "event": "COUNT",
                            "total_after": total_count,
                        })

                st.last_signed = s
                st.last_center = (px, py)

                color = (0, 255, 0) if st.counted else (255, 255, 255)
                cv2.rectangle(frame_stab, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)

                label_parts = []
                if DRAW_TRACK_IDS:
                    label_parts.append(f"ID {tid}")
                if DRAW_CONF:
                    label_parts.append(f"{confs[i]:.2f}")
                if st.counted:
                    label_parts.append("COUNTED")

                if label_parts:
                    cv2.putText(frame_stab, " | ".join(label_parts),
                                (int(x1), max(20, int(y1) - 8)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

                if DEBUG_DRAW_STATE_TEXT:
                    txt = f"s={s:.1f} in={int(inside)} streak={st.inside_streak} crossed={int(st.crossed)}"
                    cv2.putText(frame_stab, txt, (int(x1), int(y2) + 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

        out.write(frame_stab)

    cap.release()
    out.release()

    pd.DataFrame(events).to_csv(OUTPUT_CSV, index=False)
    print("Saved:", OUTPUT_VIDEO, flush=True)
    print("Saved:", OUTPUT_CSV, flush=True)
    print("Total Loaded Count =", total_count, flush=True)


if __name__ == "__main__":
    main()
