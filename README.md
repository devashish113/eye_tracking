# 👁️ Real-Time Eye Pupil Tracker

A production-ready Python application for real-time pupil tracking and gaze direction visualization using OpenCV and MediaPipe Face Mesh.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8+-green.svg)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10+-orange.svg)

## ✨ Features

- **Real-time pupil detection** using MediaPipe Face Mesh with iris landmarks
- **Gaze direction visualization** with perpendicular ray projection
- **Both-eyes support** with independent tracking toggles
- **Smooth tracking** using moving average filter
- **FPS counter** for performance monitoring
- **Modular architecture** for easy customization

## 📁 Project Structure

```
pupil_tracker/
├── requirements.txt          # Python dependencies
├── README.md                 # This file
└── src/
    ├── __init__.py           # Package initialization
    ├── main.py               # Entry point
    ├── config.py             # Configuration constants
    ├── face_mesh.py          # MediaPipe wrapper
    ├── iris_detector.py      # Iris/pupil detection
    ├── gaze_estimator.py     # Gaze vector computation
    ├── visualizer.py         # Drawing utilities
    ├── smoother.py           # Moving average filter
    └── utils.py              # FPS counter, helpers
```

## 🚀 Quick Start

### 1. Clone/Download the Project

```bash
cd c:\Users\Lenovo\Desktop\pupil_tracker
```

### 2. Create Virtual Environment (Recommended)

```bash
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
python -m src.main
```

## 🎮 Controls

| Key | Action |
|-----|--------|
| `ESC` | Exit application |
| `L` | Toggle left eye tracking |
| `R` | Toggle right eye tracking |
| `S` | Toggle smoothing on/off |

## 📐 Technical Explanation

### MediaPipe Iris Landmarks

MediaPipe Face Mesh provides **478 landmarks** when `refine_landmarks=True`. The iris-specific landmarks are:

| Eye | Center Index | Boundary Indices |
|-----|--------------|------------------|
| Left | 468 | 469, 470, 471, 472 |
| Right | 473 | 474, 475, 476, 477 |

**Iris vs Face Mesh Landmarks:**
- Regular face mesh provides 468 landmarks covering face contour, lips, etc.
- With `refine_landmarks=True`, 10 additional iris landmarks are added (5 per eye)
- Iris landmarks provide submillimeter precision for pupil tracking

### Eye Corner Landmarks

Used for computing the eye axis:

| Eye | Inner Corner | Outer Corner |
|-----|--------------|--------------|
| Left | 133 | 33 |
| Right | 362 | 263 |

### Gaze Direction Math

The gaze direction is approximated using a **perpendicular vector** to the eye axis:

```
1. Eye Axis Vector:
   axis = outer_corner - inner_corner

2. Perpendicular Vector:
   perpendicular = (-axis.y, axis.x)

3. Normalize:
   gaze_direction = perpendicular / ||perpendicular||

4. Ray Endpoint:
   endpoint = pupil_center + gaze_direction × scale
```

This creates a ray pointing "outward" from the pupil, perpendicular to the eye's horizontal axis.

## ⚠️ Limitations of 2D Gaze Estimation

| Limitation | Description |
|------------|-------------|
| **No depth** | Cannot estimate Z-axis (how far the user is looking) |
| **Head pose** | Accuracy decreases with tilted/rotated heads |
| **Vergence** | Does not account for eyes converging on near objects |
| **Approximation** | Perpendicular vector is a simplification of true 3D gaze |

## 🛠️ Error Handling

The application handles common error cases:

1. **No camera detected**: Displays helpful error message with troubleshooting steps
2. **No face detected**: Shows "No face detected" overlay and resets smoothing
3. **Frame capture failure**: Continues gracefully without crashing
4. **Keyboard interrupt**: Clean shutdown with resource cleanup

## 📊 Performance

- **Target FPS**: 30+ on modern laptops
- **Resolution**: 640x480 (configurable in `config.py`)
- **CPU Usage**: Moderate (MediaPipe is optimized)

## 🔧 Configuration

Edit `src/config.py` to customize:

```python
# Camera settings
CAMERA_INDEX = 0          # Change if using external camera
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

# Visualization
GAZE_RAY_LENGTH = 100     # Length of gaze ray in pixels
SMOOTHING_WINDOW_SIZE = 5 # Frames for moving average

# Colors (BGR format)
GAZE_RAY_COLOR = (0, 255, 0)  # Green
```

## 🚀 Suggested Improvements

For a more advanced implementation, consider:

1. **3D Gaze Estimation**
   - Use head pose estimation with rotation vectors
   - Map 2D pupil position to 3D gaze direction

2. **Calibration System**
   - User-specific calibration for improved accuracy
   - 9-point gaze calibration grid

3. **Screen Mapping**
   - Map gaze direction to screen coordinates
   - Useful for eye-controlled interfaces

4. **Blink Detection**
   - Track eye aspect ratio for blink detection
   - Implement blink-based interactions

5. **Data Recording**
   - Log pupil positions over time
   - Export for analysis or ML training

6. **Multi-face Support**
   - Track multiple faces simultaneously
   - Useful for group settings

## 📝 License

This project is open source and available for educational purposes.

## 🤝 Contributing

Feel free to submit issues and pull requests to improve this project!

---

**Built with ❤️ using Python, OpenCV, and MediaPipe**
