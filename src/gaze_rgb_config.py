from pathlib import Path

MODEL_PATH = Path(__file__).parent.parent / "yolo_model" / "last_aria_4.pt"
CROP_SIZE = 200
RESIZE_SIZE = 1080
DEFAULT_GAZE_PEAK_WINDOW = 3
DEFAULT_GAZE_PEAK_RADIUS = 15.0
DEFAULT_GAZE_BOUNDARY_RADIUS = 15.0
DEFAULT_GAZE_MIN_BOUNDARY_POINTS = 2
MSD_THRESHOLD = 50.0 # 400 for wifi

# ArUco (DICT_4X4_50) marker ID used as the gaze calibration reference, shared
# by gaze_detect.py (sampling) and GazeOverlay (drawing on the displayed frame).
CALIB_MARKER_ID = 3
# RGB display delay in received frames; gaze_detect.py uses the same value to
# pair calibration samples with the frame gaze_rgb_visualizer shows.
RGB_BUFFER_DELAY_FRAMES = 5

# Seconds /gaze_label keeps publishing after releasing b button
GAZE_LABEL_TAIL_SEC = 2.0
# time to wait for /transcription publish after /gaze_label is published
TRANSCRIPTION_HOLD_SEC = 0.5
