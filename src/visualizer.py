"""
Visualization module for drawing eye tracking overlays.

This module provides functions to draw:
- Iris boundary polygons
- Pupil center dots
- Gaze direction rays
- FPS and status text overlays
"""

import cv2
import numpy as np
from typing import Optional, Tuple

from . import config
from .iris_detector import IrisData
from .gaze_estimator import GazeVector


def draw_iris_boundary(
    frame: np.ndarray,
    iris_data: IrisData,
    color: Tuple[int, int, int] = config.IRIS_BOUNDARY_COLOR,
    thickness: int = config.IRIS_LINE_THICKNESS
) -> np.ndarray:
    """
    Draw the iris boundary polygon on the frame.
    
    Args:
        frame: Input image (will be modified in place)
        iris_data: IrisData containing boundary points
        color: BGR color tuple for the boundary
        thickness: Line thickness in pixels
        
    Returns:
        Modified frame with iris boundary drawn
    """
    if not iris_data.is_valid:
        return frame
    
    # Draw polygon connecting boundary points
    points = iris_data.boundary_points.reshape((-1, 1, 2))
    cv2.polylines(frame, [points], isClosed=True, 
                  color=color, thickness=thickness)
    
    # Also draw small circles at each boundary point
    for point in iris_data.boundary_points:
        cv2.circle(frame, tuple(point), 2, color, -1)
    
    return frame


def draw_pupil_center(
    frame: np.ndarray,
    center: np.ndarray,
    color: Tuple[int, int, int] = config.PUPIL_CENTER_COLOR,
    radius: int = config.PUPIL_DOT_RADIUS
) -> np.ndarray:
    """
    Draw the pupil center point on the frame.
    
    Args:
        frame: Input image (will be modified in place)
        center: (x, y) coordinates of pupil center
        color: BGR color tuple for the dot
        radius: Dot radius in pixels
        
    Returns:
        Modified frame with pupil center drawn
    """
    cv2.circle(frame, tuple(center), radius, color, -1)
    
    # Draw a small cross for better visibility
    cross_size = radius + 2
    x, y = center
    cv2.line(frame, (x - cross_size, y), (x + cross_size, y), color, 1)
    cv2.line(frame, (x, y - cross_size), (x, y + cross_size), color, 1)
    
    return frame


def draw_gaze_ray(
    frame: np.ndarray,
    gaze: GazeVector,
    color: Tuple[int, int, int] = config.GAZE_RAY_COLOR,
    thickness: int = config.GAZE_RAY_THICKNESS
) -> np.ndarray:
    """
    Draw the gaze direction ray on the frame.
    
    The ray starts from the pupil center and extends outward
    in the estimated gaze direction.
    
    Args:
        frame: Input image (will be modified in place)
        gaze: GazeVector containing origin and endpoint
        color: BGR color tuple for the ray
        thickness: Line thickness in pixels
        
    Returns:
        Modified frame with gaze ray drawn
    """
    if not gaze.is_valid:
        return frame
    
    # Draw the main ray line
    cv2.line(
        frame,
        tuple(gaze.origin),
        tuple(gaze.endpoint),
        color,
        thickness
    )
    
    # Draw arrowhead at the endpoint
    arrow_length = 10
    arrow_angle = np.pi / 6  # 30 degrees
    
    # Calculate arrowhead points
    direction = gaze.direction
    angle = np.arctan2(direction[1], direction[0])
    
    left_angle = angle + np.pi - arrow_angle
    right_angle = angle + np.pi + arrow_angle
    
    left_point = (
        int(gaze.endpoint[0] + arrow_length * np.cos(left_angle)),
        int(gaze.endpoint[1] + arrow_length * np.sin(left_angle))
    )
    right_point = (
        int(gaze.endpoint[0] + arrow_length * np.cos(right_angle)),
        int(gaze.endpoint[1] + arrow_length * np.sin(right_angle))
    )
    
    # Draw arrowhead lines
    cv2.line(frame, tuple(gaze.endpoint), left_point, color, thickness)
    cv2.line(frame, tuple(gaze.endpoint), right_point, color, thickness)
    
    return frame


def draw_debug_overlay(
    frame: np.ndarray,
    gaze: GazeVector,
    show_contour: bool = True,
    show_eye_center: bool = True
) -> np.ndarray:
    """
    Draw debug overlay showing eye contour, eye center, and pupil.
    
    NEW FEATURE: Visualizes the improved gaze estimation internals.
    
    Args:
        frame: Input image (will be modified in place)
        gaze: GazeVector with eye_center and contour_points
        show_contour: Whether to draw eye contour points
        show_eye_center: Whether to draw eye center dot
        
    Returns:
        Modified frame with debug overlay
    """
    if not gaze.is_valid:
        return frame
    
    # Draw eye contour points (small cyan dots)
    if show_contour and len(gaze.contour_points) > 0:
        for point in gaze.contour_points:
            cv2.circle(frame, tuple(point), 1, (255, 255, 0), -1)  # Cyan
    
    # Draw eye center (blue dot - larger than contour points)
    if show_eye_center:
        eye_center = gaze.eye_center.astype(np.int32)
        cv2.circle(frame, tuple(eye_center), 4, (255, 0, 0), -1)  # Blue
        
        # Draw small cross at eye center
        cv2.line(frame, (eye_center[0] - 5, eye_center[1]), 
                 (eye_center[0] + 5, eye_center[1]), (255, 0, 0), 1)
        cv2.line(frame, (eye_center[0], eye_center[1] - 5), 
                 (eye_center[0], eye_center[1] + 5), (255, 0, 0), 1)
    
    return frame


def draw_fps(
    frame: np.ndarray,
    fps: float,
    position: Tuple[int, int] = (10, 30),
    color: Tuple[int, int, int] = config.FPS_TEXT_COLOR,
    font_scale: float = config.FPS_FONT_SCALE
) -> np.ndarray:
    """
    Draw FPS counter on the frame.
    
    Args:
        frame: Input image (will be modified in place)
        fps: Current FPS value
        position: (x, y) position for text
        color: BGR color tuple for text
        font_scale: Font size scale
        
    Returns:
        Modified frame with FPS text
    """
    text = f"FPS: {fps:.1f}"
    
    # Draw background rectangle for better readability
    (text_width, text_height), baseline = cv2.getTextSize(
        text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, config.FONT_THICKNESS
    )
    
    cv2.rectangle(
        frame,
        (position[0] - 5, position[1] - text_height - 5),
        (position[0] + text_width + 5, position[1] + baseline + 5),
        (0, 0, 0),
        -1
    )
    
    cv2.putText(
        frame,
        text,
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        color,
        config.FONT_THICKNESS
    )
    
    return frame


def draw_status_text(
    frame: np.ndarray,
    status_lines: list,
    start_position: Tuple[int, int] = (10, 60),
    color: Tuple[int, int, int] = config.INFO_TEXT_COLOR,
    font_scale: float = config.INFO_FONT_SCALE
) -> np.ndarray:
    """
    Draw multiple status text lines on the frame.
    
    Args:
        frame: Input image (will be modified in place)
        status_lines: List of strings to display
        start_position: (x, y) starting position
        color: BGR color tuple for text
        font_scale: Font size scale
        
    Returns:
        Modified frame with status text
    """
    y_offset = 0
    line_height = 20
    
    for line in status_lines:
        position = (start_position[0], start_position[1] + y_offset)
        cv2.putText(
            frame,
            line,
            position,
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            color,
            1
        )
        y_offset += line_height
    
    return frame


def draw_no_face_warning(
    frame: np.ndarray,
    color: Tuple[int, int, int] = (0, 0, 255)
) -> np.ndarray:
    """
    Draw a warning message when no face is detected.
    
    Args:
        frame: Input image (will be modified in place)
        color: BGR color tuple for warning text
        
    Returns:
        Modified frame with warning
    """
    h, w = frame.shape[:2]
    text = "No face detected"
    
    (text_width, text_height), _ = cv2.getTextSize(
        text, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2
    )
    
    # Center the text
    x = (w - text_width) // 2
    y = (h + text_height) // 2
    
    # Draw background
    cv2.rectangle(
        frame,
        (x - 10, y - text_height - 10),
        (x + text_width + 10, y + 10),
        (0, 0, 0),
        -1
    )
    
    cv2.putText(
        frame,
        text,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        color,
        2
    )
    
    return frame


def draw_eye_label(
    frame: np.ndarray,
    position: np.ndarray,
    label: str,
    color: Tuple[int, int, int]
) -> np.ndarray:
    """
    Draw a label near an eye position.
    
    Args:
        frame: Input image
        position: (x, y) position near the eye
        label: Text label (e.g., "L" or "R")
        color: BGR color for the label
        
    Returns:
        Modified frame with label
    """
    label_pos = (int(position[0]) - 20, int(position[1]) - 20)
    cv2.putText(
        frame,
        label,
        label_pos,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        color,
        1
    )
    return frame
