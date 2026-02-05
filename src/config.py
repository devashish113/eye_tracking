"""
Configuration constants for the Eye Pupil Tracker.

This module contains all configurable parameters including:
- Camera settings
- MediaPipe face mesh parameters
- Landmark indices for iris and eye corners
- Drawing colors and visualization settings
"""

import numpy as np

# =============================================================================
# CAMERA SETTINGS
# =============================================================================
CAMERA_INDEX = 0          # Default webcam index (0 = primary camera)
CAMERA_WIDTH = 640        # Frame width in pixels
CAMERA_HEIGHT = 480       # Frame height in pixels

# =============================================================================
# MEDIAPIPE FACE MESH SETTINGS
# =============================================================================
MAX_NUM_FACES = 1                   # Maximum number of faces to detect
MIN_DETECTION_CONFIDENCE = 0.5      # Minimum confidence for face detection
MIN_TRACKING_CONFIDENCE = 0.5       # Minimum confidence for face tracking
REFINE_LANDMARKS = True             # Enable iris landmark refinement

# =============================================================================
# IRIS LANDMARK INDICES
# MediaPipe Face Mesh provides 478 landmarks when refine_landmarks=True
# Landmarks 468-477 are iris-specific landmarks (5 per eye)
# =============================================================================

# Left Eye Iris Landmarks
LEFT_IRIS_CENTER = 468          # Center of left iris (pupil position)
LEFT_IRIS_LANDMARKS = [         # Boundary points of left iris
    469,  # Right point
    470,  # Top point
    471,  # Left point
    472   # Bottom point
]

# Right Eye Iris Landmarks
RIGHT_IRIS_CENTER = 473         # Center of right iris (pupil position)
RIGHT_IRIS_LANDMARKS = [        # Boundary points of right iris
    474,  # Right point
    475,  # Top point
    476,  # Left point
    477   # Bottom point
]

# =============================================================================
# EYE CORNER LANDMARK INDICES
# Used for computing the eye axis and gaze direction
# =============================================================================

# Left Eye Corners
LEFT_EYE_INNER_CORNER = 133     # Inner corner (near nose)
LEFT_EYE_OUTER_CORNER = 33      # Outer corner (near ear)

# Right Eye Corners
RIGHT_EYE_INNER_CORNER = 362    # Inner corner (near nose)
RIGHT_EYE_OUTER_CORNER = 263    # Outer corner (near ear)

# =============================================================================
# EYE CONTOUR LANDMARK INDICES (FULL EYE OUTLINE)
# Used for computing accurate eye center from full contour
# These are the indices that form the complete eye outline in MediaPipe
# =============================================================================

# Left Eye Full Contour (16 points around the eye)
LEFT_EYE_CONTOUR = [
    33, 7, 163, 144, 145, 153, 154, 155, 133,  # Lower lid
    173, 157, 158, 159, 160, 161, 246           # Upper lid
]

# Right Eye Full Contour (16 points around the eye)
RIGHT_EYE_CONTOUR = [
    263, 249, 390, 373, 374, 380, 381, 382, 362,  # Lower lid
    398, 384, 385, 386, 387, 388, 466              # Upper lid
]

# =============================================================================
# GAZE ESTIMATION SETTINGS
# =============================================================================
GAZE_RAY_SCALE_FACTOR = 3.0     # Ray length = eye_width * this factor
EMA_ALPHA = 0.4                # Exponential moving average alpha (0.3-0.5 = smooth)
DEBUG_OVERLAY_ENABLED = True   # Show eye center, contour points in debug mode

# =============================================================================
# VISUALIZATION SETTINGS
# =============================================================================

# Colors (BGR format for OpenCV)
IRIS_BOUNDARY_COLOR = (0, 255, 255)     # Yellow - iris boundary polygon
PUPIL_CENTER_COLOR = (0, 0, 255)        # Red - pupil center dot
GAZE_RAY_COLOR = (0, 255, 0)            # Green - gaze direction ray
LEFT_EYE_COLOR = (255, 100, 100)        # Light blue - left eye indicators
RIGHT_EYE_COLOR = (100, 100, 255)       # Light red - right eye indicators
FPS_TEXT_COLOR = (255, 255, 255)        # White - FPS counter text
INFO_TEXT_COLOR = (200, 200, 200)       # Light gray - info text

# Drawing parameters
PUPIL_DOT_RADIUS = 4                    # Radius of pupil center dot in pixels
IRIS_LINE_THICKNESS = 1                 # Thickness of iris boundary lines
GAZE_RAY_THICKNESS = 2                  # Thickness of gaze ray line
GAZE_RAY_LENGTH = 100                   # Length of gaze ray in pixels

# Text settings
FPS_FONT_SCALE = 0.7
INFO_FONT_SCALE = 0.5
FONT_THICKNESS = 2

# =============================================================================
# SMOOTHING SETTINGS
# =============================================================================
SMOOTHING_WINDOW_SIZE = 5               # Number of frames for moving average
SMOOTHING_ENABLED = True                # Enable/disable smoothing

# =============================================================================
# APPLICATION SETTINGS
# =============================================================================
WINDOW_NAME = "Real-Time Eye Pupil Tracker"
EXIT_KEY = 27                           # ESC key ASCII code
TOGGLE_LEFT_EYE_KEY = ord('l')          # 'L' key to toggle left eye
TOGGLE_RIGHT_EYE_KEY = ord('r')         # 'R' key to toggle right eye
TOGGLE_SMOOTHING_KEY = ord('s')         # 'S' key to toggle smoothing
