"""
Real-Time Eye Pupil Tracker - Main Application

This is the entry point for the eye pupil tracking application.
It integrates all modules to provide real-time pupil tracking with
gaze direction visualization using a webcam.

CONTROLS:
---------
- ESC: Exit the application
- L: Toggle left eye tracking
- R: Toggle right eye tracking  
- S: Toggle smoothing on/off

FEATURES:
---------
- Real-time face detection with MediaPipe Face Mesh
- Iris landmark extraction and visualization
- Pupil center detection for both eyes
- Gaze direction estimation using perpendicular vectors
- FPS counter overlay
- Moving average smoothing for stable tracking
"""

import cv2
import sys
import numpy as np

# Import local modules
from . import config
from .face_mesh import FaceMeshDetector
from .iris_detector import IrisDetector
from .gaze_estimator import GazeEstimator
from .smoother import PupilSmoother
from .visualizer import (
    draw_iris_boundary,
    draw_pupil_center,
    draw_gaze_ray,
    draw_debug_overlay,
    draw_fps,
    draw_status_text,
    draw_no_face_warning,
    draw_eye_label
)
from .utils import FPSCounter, setup_camera, release_camera, TrackerState


def process_frame(
    frame: np.ndarray,
    face_detector: FaceMeshDetector,
    iris_detector: IrisDetector,
    gaze_estimator: GazeEstimator,
    smoother: PupilSmoother,
    tracker_state: TrackerState
) -> np.ndarray:
    """
    Process a single video frame for eye tracking.
    
    Args:
        frame: Input BGR frame from camera
        face_detector: MediaPipe face mesh detector
        iris_detector: Iris landmark extractor
        gaze_estimator: Gaze direction calculator
        smoother: Pupil position smoother
        tracker_state: Current tracking settings
        
    Returns:
        Annotated frame with tracking visualization
    """
    # Detect face landmarks
    landmarks = face_detector.detect(frame)
    
    if landmarks is None:
        # No face detected - reset smoother, gaze estimator, and show warning
        smoother.reset()
        gaze_estimator.reset()  # Reset EMA filters on face loss
        draw_no_face_warning(frame)
        return frame
    
    # Extract iris data for both eyes
    eye_data = iris_detector.detect(landmarks.pixel_coords)
    
    # Process left eye
    if tracker_state.track_left_eye and eye_data.left and eye_data.left.is_valid:
        left_iris = eye_data.left
        
        # Apply smoothing to pupil center
        smoothed_center = smoother.smooth_left(left_iris.center)
        
        # Draw iris boundary
        draw_iris_boundary(frame, left_iris, config.LEFT_EYE_COLOR)
        
        # Draw pupil center
        draw_pupil_center(frame, smoothed_center, config.PUPIL_CENTER_COLOR)
        
        # Estimate and draw gaze ray
        gaze = gaze_estimator.estimate_left_eye(
            smoothed_center, 
            landmarks.pixel_coords
        )
        draw_gaze_ray(frame, gaze, config.GAZE_RAY_COLOR)
        
        # Draw eye label
        draw_eye_label(frame, smoothed_center, "L", config.LEFT_EYE_COLOR)
    
    # Process right eye
    if tracker_state.track_right_eye and eye_data.right and eye_data.right.is_valid:
        right_iris = eye_data.right
        
        # Apply smoothing to pupil center
        smoothed_center = smoother.smooth_right(right_iris.center)
        
        # Draw iris boundary
        draw_iris_boundary(frame, right_iris, config.RIGHT_EYE_COLOR)
        
        # Draw pupil center
        draw_pupil_center(frame, smoothed_center, config.PUPIL_CENTER_COLOR)
        
        # Estimate and draw gaze ray
        gaze = gaze_estimator.estimate_right_eye(
            smoothed_center,
            landmarks.pixel_coords
        )
        draw_gaze_ray(frame, gaze, config.GAZE_RAY_COLOR)
        
        # Draw eye label
        draw_eye_label(frame, smoothed_center, "R", config.RIGHT_EYE_COLOR)
    
    return frame


def main():
    """
    Main application entry point.
    
    Initializes all components and runs the main processing loop.
    """
    print("=" * 50)
    print("Real-Time Eye Pupil Tracker")
    print("=" * 50)
    print("\nControls:")
    print("  ESC - Exit")
    print("  L   - Toggle left eye tracking")
    print("  R   - Toggle right eye tracking")
    print("  S   - Toggle smoothing")
    print("\nInitializing...")
    
    # Initialize camera
    cap = setup_camera(
        config.CAMERA_INDEX,
        config.CAMERA_WIDTH,
        config.CAMERA_HEIGHT
    )
    
    if cap is None:
        print("\nError: Failed to initialize camera!")
        print("Please check:")
        print("  1. Camera is connected")
        print("  2. Camera is not being used by another application")
        print("  3. Camera permissions are granted")
        sys.exit(1)
    
    # Initialize components
    face_detector = FaceMeshDetector()
    iris_detector = IrisDetector()
    gaze_estimator = GazeEstimator()
    smoother = PupilSmoother()
    tracker_state = TrackerState()
    fps_counter = FPSCounter()
    
    print("Initialization complete. Starting tracking...")
    print("\nPress ESC to exit\n")
    
    try:
        while True:
            # Capture frame
            ret, frame = cap.read()
            
            if not ret or frame is None:
                print("Warning: Failed to capture frame")
                continue
            
            # Flip frame horizontally for mirror effect
            frame = cv2.flip(frame, 1)
            
            # Process the frame
            frame = process_frame(
                frame,
                face_detector,
                iris_detector,
                gaze_estimator,
                smoother,
                tracker_state
            )
            
            # Update and draw FPS
            fps = fps_counter.update()
            draw_fps(frame, fps)
            
            # Draw status information
            status_lines = [
                f"Left Eye: {'ON' if tracker_state.track_left_eye else 'OFF'}",
                f"Right Eye: {'ON' if tracker_state.track_right_eye else 'OFF'}",
                f"Smoothing: {'ON' if smoother.enabled else 'OFF'}",
                "",
                "Press L/R to toggle eyes, S for smoothing"
            ]
            draw_status_text(frame, status_lines)
            
            # Display the frame
            cv2.imshow(config.WINDOW_NAME, frame)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            
            if key == config.EXIT_KEY:  # ESC
                print("\nExiting...")
                break
            elif key == config.TOGGLE_LEFT_EYE_KEY:  # L
                state = tracker_state.toggle_left_eye()
                print(f"Left eye tracking: {'ON' if state else 'OFF'}")
            elif key == config.TOGGLE_RIGHT_EYE_KEY:  # R
                state = tracker_state.toggle_right_eye()
                print(f"Right eye tracking: {'ON' if state else 'OFF'}")
            elif key == config.TOGGLE_SMOOTHING_KEY:  # S
                state = smoother.toggle()
                print(f"Smoothing: {'ON' if state else 'OFF'}")
    
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    
    finally:
        # Cleanup
        face_detector.close()
        release_camera(cap)
        print("Cleanup complete. Goodbye!")


if __name__ == "__main__":
    main()
