"""
Gaze direction estimation module.

This module computes the gaze direction vector based on the relative
position of the pupil center to the eye center.

GAZE MATH:
==========
1. Eye Center = midpoint of inner and outer eye corners
2. Gaze Vector = pupil_center - eye_center
3. Normalize and scale for visualization

LANDMARK INDICES:
=================
Left Eye:  Inner=133, Outer=33,  Iris Center=468
Right Eye: Inner=362, Outer=263, Iris Center=473
"""

import numpy as np
from typing import Optional, Tuple, NamedTuple

from . import config


class GazeVector(NamedTuple):
    """Container for gaze direction data."""
    origin: np.ndarray       # Starting point (pupil center)
    direction: np.ndarray    # Unit direction vector
    endpoint: np.ndarray     # Endpoint for visualization
    is_valid: bool           # Whether calculation succeeded


class GazeEstimator:
    """
    Estimates gaze direction from eye landmarks.
    
    Gaze = pupil_center - eye_center
    This vector points in the direction the eye is looking.
    """
    
    def __init__(self, ray_length: int = config.GAZE_RAY_LENGTH):
        """
        Initialize the gaze estimator.
        
        Args:
            ray_length: Length of the gaze ray in pixels for visualization
        """
        self.ray_length = ray_length
        
        # Eye corner landmark indices
        self.left_inner = config.LEFT_EYE_INNER_CORNER    # 133
        self.left_outer = config.LEFT_EYE_OUTER_CORNER    # 33
        self.right_inner = config.RIGHT_EYE_INNER_CORNER  # 362
        self.right_outer = config.RIGHT_EYE_OUTER_CORNER  # 263
        
        self._printed_info = False
    
    def _print_landmark_info(self):
        """Print which landmarks are being used (once)."""
        if not self._printed_info:
            print("\n[GazeEstimator] Using landmarks:")
            print(f"  Left Eye:  Inner={self.left_inner}, Outer={self.left_outer}")
            print(f"  Right Eye: Inner={self.right_inner}, Outer={self.right_outer}")
            print()
            self._printed_info = True
    
    def reset(self):
        """Reset method (placeholder for compatibility)."""
        pass
    
    def estimate_left_eye(
        self,
        pupil_center: np.ndarray,
        pixel_coords: np.ndarray
    ) -> GazeVector:
        """Estimate gaze direction for the left eye."""
        self._print_landmark_info()
        
        inner_corner = pixel_coords[self.left_inner]
        outer_corner = pixel_coords[self.left_outer]
        
        return self._compute_gaze(pupil_center, inner_corner, outer_corner)
    
    def estimate_right_eye(
        self,
        pupil_center: np.ndarray,
        pixel_coords: np.ndarray
    ) -> GazeVector:
        """Estimate gaze direction for the right eye."""
        self._print_landmark_info()
        
        inner_corner = pixel_coords[self.right_inner]
        outer_corner = pixel_coords[self.right_outer]
        
        return self._compute_gaze(pupil_center, inner_corner, outer_corner)
    
    def _compute_gaze(
        self,
        pupil_center: np.ndarray,
        inner_corner: np.ndarray,
        outer_corner: np.ndarray
    ) -> GazeVector:
        """
        Compute gaze direction from pupil position relative to eye center.
        
        Args:
            pupil_center: (x, y) pupil center coordinates
            inner_corner: (x, y) inner corner coordinates
            outer_corner: (x, y) outer corner coordinates
            
        Returns:
            GazeVector containing direction and endpoint
        """
        try:
            # Convert to float for precise calculation
            pupil = pupil_center.astype(float)
            inner = inner_corner.astype(float)
            outer = outer_corner.astype(float)
            
            # Eye center = midpoint between corners
            eye_center = (inner + outer) / 2.0
            
            # Gaze vector = pupil position relative to eye center
            gaze_vector = pupil - eye_center
            
            # Normalize with divide-by-zero protection
            magnitude = np.linalg.norm(gaze_vector)
            
            if magnitude < 1e-6:
                return GazeVector(
                    origin=pupil_center.astype(np.int32),
                    direction=np.array([0.0, -1.0]),
                    endpoint=(pupil + np.array([0, -self.ray_length])).astype(np.int32),
                    is_valid=False
                )
            
            direction = gaze_vector / magnitude
            
            # Compute ray endpoint
            endpoint = pupil + direction * self.ray_length
            
            return GazeVector(
                origin=pupil_center.astype(np.int32),
                direction=direction,
                endpoint=endpoint.astype(np.int32),
                is_valid=True
            )
            
        except Exception as e:
            print(f"[GazeEstimator] Error: {e}")
            return GazeVector(
                origin=pupil_center.astype(np.int32),
                direction=np.array([0.0, -1.0]),
                endpoint=(pupil_center + np.array([0, -self.ray_length])).astype(np.int32),
                is_valid=False
            )
