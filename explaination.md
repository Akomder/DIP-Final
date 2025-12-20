# Explanation

## Object Counting (object-counting.py)
- **What it does**: Counts selected object classes (person, car) as they cross a defined region (line, rectangle, or polygon).
- **How it works**: Reads video with OpenCV → detects objects using YOLO11 → tracks them with BoT-SORT → increments counts when trajectories cross the region → writes annotated output.
- **Key settings**:
  - `cap = cv2.VideoCapture("path/to/video.mp4")`: set your video path.
  - `region_points = [...]`: define the counting area.
  - `model="yolo11n.pt"`: choose model size (n/m/l) for speed vs accuracy.
  - `classes=[0, 2]`: COCO class IDs to count.
  - `tracker="botsort.yaml"`: tracking config; try `bytetrack.yaml` if IDs flicker.
- **Output**: `object_counting_output.avi` with boxes, IDs, and counts.

## Heatmap (heatmap.py)
- **What it does**: Builds a density heatmap showing where detected objects spend time.
- **How it works**: For each frame, YOLO11 detects objects → positions accumulate into a heatmap buffer → a colormap overlay highlights hotspots → frames are written to a video.
- **Key settings**:
  - `cap = cv2.VideoCapture("video.mp4")`: set input video.
  - `region_points = [...]`: optional focus area; use a polygon if needed.
  - `model="yolo11n.pt"`: pick model variant per hardware.
  - `classes=[0, 2]`: which classes to include in the heatmap.
  - `colormap=cv2.COLORMAP_PARULA`: change to `COLORMAP_JET`, `HOT`, `VIRIDIS`, etc.
- **Output**: `heatmap_output.avi` with colored density overlay.

## Speed Estimation (speed-estimation.py)
- **What it does**: Estimates real-world speed of tracked objects and overlays vectors/values.
- **How it works**: YOLO11 detects objects → tracker maintains IDs → pixel displacement across frames is converted to meters using `meter_per_pixel` → speed = distance × FPS × 3.6 (km/h) → overlay on video.
- **Key settings**:
  - `meter_per_pixel=0.05`: calibrate using a known distance in the scene.
  - `fps=fps`: auto-read from video; keep accurate for correct speed.
  - `max_speed=120`: clamp display and filter outliers.
  - `max_hist=5`: history length to smooth speed.
  - `model="yolo11n.pt"`, `classes=[0, 2]`: model and class filter.
- **Output**: `speed_management.avi` with speeds and trajectories.

---

## General Tips
- **Model choice**: `yolo11n` (fast), `yolo11m` (balanced), `yolo11l` (best accuracy, slower/GPU).
- **Resolution**: Higher `imgsz` improves small-object recall; may reduce FPS.
- **Performance**: Use GPU (`device=0`) if available; consider frame skipping for slow hardware.
- **Paths**: Always set your actual video path before running.
- **Dependencies**: `pip install ultralytics opencv-python`.

## Quick Calibration for Speed
1. Measure a known real-world distance visible in the video.
2. Count its pixel length in a frame.
3. Set `meter_per_pixel = real_meters / pixel_length`.


