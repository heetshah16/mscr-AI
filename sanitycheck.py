import sys
import time
from pathlib import Path

import cv2
import numpy as np


# ======== EDIT THESE ========
VIDEO_PATH = "input.mp4"   # <-- put your video path here
PLAY_SECONDS = 8.0         # how long to play the video
# ============================


def gui_check() -> bool:
    """
    Returns True if an OpenCV window can be created and shown without errors.
    """
    try:
        img = np.zeros((220, 760, 3), dtype=np.uint8)
        cv2.putText(img, "OpenCV GUI sanity check", (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        cv2.putText(img, "If you can see this window, GUI works.", (20, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
        cv2.putText(img, "Press any key (or wait 1.5s).", (20, 170),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)

        cv2.imshow("GUI_CHECK", img)
        cv2.waitKey(1500)
        cv2.destroyWindow("GUI_CHECK")
        return True
    except Exception as e:
        print("❌ GUI check failed:", repr(e))
        return False


def video_open_check(video_path: str) -> bool:
    """
    Returns True if video can be opened and first frame read.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("❌ VideoCapture could not open the file:", video_path)
        cap.release()
        return False

    ok, frame = cap.read()
    if not ok or frame is None:
        print("❌ Opened video but could not read the first frame (codec/path issue).")
        cap.release()
        return False

    h, w = frame.shape[:2]
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    total = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
    print(f"✅ Video opened. First frame: {w}x{h}, FPS: {fps:.2f}, Frames: {int(total)}")
    cap.release()
    return True


def play_video(video_path: str, seconds: float):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("❌ Cannot open video for playback.")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1:
        fps = 30.0
    delay_ms = int(1000 / fps)

    end_time = time.time() + seconds
    print("▶ Playing... press 'q' to quit early.")

    while time.time() < end_time:
        ok, frame = cap.read()
        if not ok or frame is None:
            print("Reached end of video or frame read failed.")
            break

        cv2.imshow("VIDEO_PLAYBACK", frame)
        key = cv2.waitKey(delay_ms) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            break

    cap.release()
    cv2.destroyWindow("VIDEO_PLAYBACK")
    print("Done.")


def main():
    video_path = str(Path(VIDEO_PATH).expanduser())

    print("Python executable:", sys.executable)
    print("OpenCV version:", cv2.__version__)
    print("Video path:", video_path)

    if not gui_check():
        print(
            "\nLikely causes:\n"
            "- Running in a headless session (SSH/Docker/WSL without display)\n"
            "- macOS permission / running Python from a non-GUI context\n"
            "- OpenCV build missing GUI backend (rare if opencv-python is installed)\n"
        )
        return

    if not video_open_check(video_path):
        print(
            "\nLikely causes:\n"
            "- Incorrect path\n"
            "- Codec not supported by your OpenCV build\n"
            "- Video is corrupted\n"
        )
        return

    play_video(video_path, PLAY_SECONDS)


if __name__ == "__main__":
    main()
