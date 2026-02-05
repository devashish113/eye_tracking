"""
MediaPipe Face Mesh wrapper module.

This module provides a clean interface to MediaPipe's Face Landmarker (Tasks API)
with iris landmark refinement enabled for pupil tracking.

Note: MediaPipe 0.10.x uses the new Tasks API instead of the legacy mp.solutions API.
"""

import cv2
import numpy as np
import os
from typing import Optional, Tuple, List, NamedTuple

import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

from . import config


class FaceLandmarks(NamedTuple):
    """Container for face landmark data."""
    normalized: List          # Normalized landmarks (0-1 range)
    pixel_coords: np.ndarray  # Pixel coordinates (x, y) for each landmark
    image_shape: Tuple[int, int, int]  # Original image shape (h, w, c)


class FaceMeshDetector:
    """
    Wrapper class for MediaPipe Face Landmarker detector (Tasks API).
    
    This class initializes MediaPipe Face Landmarker with iris landmark refinement
    and provides methods to detect face landmarks in video frames.
    
    Attributes:
        detector: MediaPipe FaceLandmarker instance
    """
    
    def __init__(
        self,
        max_num_faces: int = config.MAX_NUM_FACES,
        min_detection_confidence: float = config.MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence: float = config.MIN_TRACKING_CONFIDENCE,
        refine_landmarks: bool = config.REFINE_LANDMARKS
    ):
        """
        Initialize the Face Landmarker detector.
        
        Args:
            max_num_faces: Maximum number of faces to detect
            min_detection_confidence: Minimum confidence for face detection
            min_tracking_confidence: Minimum confidence for landmark tracking
            refine_landmarks: If True, enables iris landmark detection (468-477)
        """
        # Get the model path (relative to this file's directory)
        model_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "face_landmarker.task"
        )
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model file not found: {model_path}\n"
                "Please download the model using:\n"
                "Invoke-WebRequest -Uri 'https://storage.googleapis.com/mediapipe-models/"
                "face_landmarker/face_landmarker/float16/1/face_landmarker.task' "
                "-OutFile 'face_landmarker.task'"
            )
        
        # Create base options with model path
        base_options = mp_tasks.BaseOptions(model_asset_path=model_path)
        
        # Create FaceLandmarker options
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_faces=max_num_faces,
            min_face_detection_confidence=min_detection_confidence,
            min_face_presence_confidence=min_tracking_confidence,
            min_tracking_confidence=min_tracking_confidence,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False
        )
        
        # Create the detector
        self.detector = vision.FaceLandmarker.create_from_options(options)
        self._refine_landmarks = refine_landmarks
    
    def detect(self, frame: np.ndarray) -> Optional[FaceLandmarks]:
        """
        Detect face landmarks in a video frame.
        
        Args:
            frame: BGR image from OpenCV (numpy array)
            
        Returns:
            FaceLandmarks object if face detected, None otherwise
        """
        # Convert BGR to RGB (MediaPipe expects RGB)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Create MediaPipe Image from numpy array
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        # Process the frame
        results = self.detector.detect(mp_image)
        
        # Check if any face was detected
        if not results.face_landmarks or len(results.face_landmarks) == 0:
            return None
        
        # Get the first face's landmarks
        face_landmarks = results.face_landmarks[0]
        
        # Convert normalized landmarks to pixel coordinates
        h, w, c = frame.shape
        pixel_coords = self._convert_to_pixel_coords(face_landmarks, w, h)
        
        return FaceLandmarks(
            normalized=face_landmarks,
            pixel_coords=pixel_coords,
            image_shape=(h, w, c)
        )
    
    def _convert_to_pixel_coords(
        self,
        landmarks,
        width: int,
        height: int
    ) -> np.ndarray:
        """
        Convert normalized landmarks to pixel coordinates.
        
        Args:
            landmarks: MediaPipe landmark list
            width: Image width in pixels
            height: Image height in pixels
            
        Returns:
            numpy array of shape (num_landmarks, 2) with (x, y) pixel coords
        """
        coords = []
        for landmark in landmarks:
            x = int(landmark.x * width)
            y = int(landmark.y * height)
            coords.append([x, y])
        
        return np.array(coords, dtype=np.int32)
    
    def close(self):
        """Release MediaPipe resources."""
        if hasattr(self, 'detector') and self.detector:
            self.detector.close()
    
    def __enter__(self):
        """Context manager entry."""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit - cleanup resources."""
        self.close()
