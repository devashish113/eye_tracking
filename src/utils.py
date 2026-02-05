"""
Utility functions and helper classes.

This module provides:
- FPS (frames per second) counter
- Error handling utilities
- General helper functions
"""

import cv2
import time
from typing import Optional


class FPSCounter:
    """
    Real-time FPS (Frames Per Second) counter.
    
    Uses a rolling window approach to calculate smooth FPS values
    that update every second.
    
    Attributes:
        fps: Current calculated FPS value
    """
    
    def __init__(self, update_interval: float = 0.5):
        """
        Initialize the FPS counter.
        
        Args:
            update_interval: How often to update FPS calculation (seconds)
        """
        self.update_interval = update_interval
        self.fps = 0.0
        self._frame_count = 0
        self._start_time = time.time()
    
    def update(self) -> float:
        """
        Call this once per frame to update FPS calculation.
        
        Returns:
            Current FPS value
        """
        self._frame_count += 1
        current_time = time.time()
        elapsed = current_time - self._start_time
        
        if elapsed >= self.update_interval:
            self.fps = self._frame_count / elapsed
            self._frame_count = 0
            self._start_time = current_time
        
        return self.fps
    
    def reset(self):
        """Reset the FPS counter."""
        self.fps = 0.0
        self._frame_count = 0
        self._start_time = time.time()


def check_camera(camera_index: int = 0) -> bool:
    """
    Check if a camera is available at the given index.
    
    Args:
        camera_index: Camera device index to check
        
    Returns:
        True if camera is available, False otherwise
    """
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        return False
    
    ret, _ = cap.read()
    cap.release()
    return ret


def setup_camera(
    camera_index: int,
    width: int,
    height: int
) -> Optional[cv2.VideoCapture]:
    """
    Initialize camera with specified settings.
    
    Args:
        camera_index: Camera device index
        width: Desired frame width
        height: Desired frame height
        
    Returns:
        VideoCapture object if successful, None otherwise
    """
    cap = cv2.VideoCapture(camera_index)
    
    if not cap.isOpened():
        print(f"Error: Cannot open camera at index {camera_index}")
        return None
    
    # Set camera resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    
    # Verify camera is working
    ret, frame = cap.read()
    if not ret or frame is None:
        print("Error: Cannot read from camera")
        cap.release()
        return None
    
    print(f"Camera initialized: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
          f"{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")
    
    return cap


def release_camera(cap: cv2.VideoCapture):
    """
    Safely release camera resources.
    
    Args:
        cap: VideoCapture object to release
    """
    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()


class TrackerState:
    """
    Manages the state of eye tracking toggles.
    
    Allows toggling left/right eye tracking on and off independently.
    """
    
    def __init__(self):
        """Initialize with both eyes enabled."""
        self.track_left_eye = True
        self.track_right_eye = True
        self.show_iris_boundary = True
        self.show_gaze_ray = True
    
    def toggle_left_eye(self) -> bool:
        """Toggle left eye tracking. Returns new state."""
        self.track_left_eye = not self.track_left_eye
        return self.track_left_eye
    
    def toggle_right_eye(self) -> bool:
        """Toggle right eye tracking. Returns new state."""
        self.track_right_eye = not self.track_right_eye
        return self.track_right_eye
    
    def get_status_string(self) -> str:
        """Get a string describing current tracking state."""
        left = "ON" if self.track_left_eye else "OFF"
        right = "ON" if self.track_right_eye else "OFF"
        return f"Left Eye: {left} | Right Eye: {right}"
