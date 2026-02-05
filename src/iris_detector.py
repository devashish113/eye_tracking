"""
Iris detection and pupil center extraction module.

This module extracts iris landmarks from MediaPipe Face Mesh output
and computes the pupil center coordinates for both eyes.
"""

import numpy as np
from typing import Optional, Tuple, Dict, NamedTuple, List

from . import config


class IrisData(NamedTuple):
    """Container for iris detection data for a single eye."""
    center: np.ndarray           # Pupil center (x, y) pixel coordinates
    boundary_points: np.ndarray  # Iris boundary points (4 points)
    is_valid: bool               # Whether detection is valid


class EyeData(NamedTuple):
    """Container for both eyes' iris data."""
    left: Optional[IrisData]
    right: Optional[IrisData]


class IrisDetector:
    """
    Detector for extracting iris landmarks and pupil centers.
    
    This class processes MediaPipe Face Mesh landmarks to extract:
    - Iris center (pupil position) for each eye
    - Iris boundary points for visualization
    
    MediaPipe provides 5 iris landmarks per eye when refine_landmarks=True:
    - 1 center point (the pupil)
    - 4 boundary points (right, top, left, bottom)
    """
    
    def __init__(self):
        """Initialize the iris detector with landmark indices from config."""
        # Left eye iris indices
        self.left_center_idx = config.LEFT_IRIS_CENTER
        self.left_boundary_idx = config.LEFT_IRIS_LANDMARKS
        
        # Right eye iris indices
        self.right_center_idx = config.RIGHT_IRIS_CENTER
        self.right_boundary_idx = config.RIGHT_IRIS_LANDMARKS
    
    def detect(self, pixel_coords: np.ndarray) -> EyeData:
        """
        Extract iris data from face mesh landmarks.
        
        Args:
            pixel_coords: numpy array of shape (478, 2) containing
                         pixel coordinates for all face landmarks
                         
        Returns:
            EyeData containing iris information for both eyes
        """
        # Validate that we have iris landmarks (478 total with refinement)
        if pixel_coords is None or len(pixel_coords) < 478:
            return EyeData(left=None, right=None)
        
        left_iris = self._extract_iris(
            pixel_coords,
            self.left_center_idx,
            self.left_boundary_idx
        )
        
        right_iris = self._extract_iris(
            pixel_coords,
            self.right_center_idx,
            self.right_boundary_idx
        )
        
        return EyeData(left=left_iris, right=right_iris)
    
    def _extract_iris(
        self,
        pixel_coords: np.ndarray,
        center_idx: int,
        boundary_indices: List[int]
    ) -> IrisData:
        """
        Extract iris data for a single eye.
        
        Args:
            pixel_coords: All face landmark coordinates
            center_idx: Index of iris center landmark
            boundary_indices: Indices of iris boundary landmarks
            
        Returns:
            IrisData for the specified eye
        """
        try:
            # Get pupil center
            center = pixel_coords[center_idx].copy()
            
            # Get boundary points
            boundary_points = np.array([
                pixel_coords[idx] for idx in boundary_indices
            ], dtype=np.int32)
            
            # Validate coordinates are within reasonable bounds
            if self._validate_coords(center) and self._validate_coords(boundary_points):
                return IrisData(
                    center=center,
                    boundary_points=boundary_points,
                    is_valid=True
                )
            else:
                return IrisData(
                    center=center,
                    boundary_points=boundary_points,
                    is_valid=False
                )
                
        except (IndexError, ValueError) as e:
            # Return invalid iris data if extraction fails
            return IrisData(
                center=np.array([0, 0]),
                boundary_points=np.zeros((4, 2), dtype=np.int32),
                is_valid=False
            )
    
    def _validate_coords(self, coords: np.ndarray) -> bool:
        """
        Validate that coordinates are reasonable (not negative or zero).
        
        Args:
            coords: Coordinate array to validate
            
        Returns:
            True if coordinates are valid, False otherwise
        """
        if coords.ndim == 1:
            return coords[0] > 0 and coords[1] > 0
        else:
            return np.all(coords > 0)
    
    def get_iris_radius(self, iris_data: IrisData) -> float:
        """
        Calculate approximate iris radius from boundary points.
        
        Args:
            iris_data: IrisData containing center and boundary points
            
        Returns:
            Approximate radius in pixels
        """
        if not iris_data.is_valid:
            return 0.0
        
        # Calculate average distance from center to boundary points
        distances = np.linalg.norm(
            iris_data.boundary_points - iris_data.center,
            axis=1
        )
        return np.mean(distances)
