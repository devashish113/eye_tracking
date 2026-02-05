"""
Moving average smoothing module for pupil tracking.

This module provides a moving average filter to smooth pupil position
coordinates, reducing jitter and providing more stable tracking.
"""

import numpy as np
from collections import deque
from typing import Optional

from . import config


class MovingAverageFilter:
    """
    A simple moving average filter for smoothing 2D coordinates.
    
    The filter maintains a sliding window of recent positions and
    returns the average, which helps reduce noise and jitter in
    pupil tracking.
    
    Attributes:
        window_size: Number of frames to average over
        buffer: Deque storing recent coordinate values
    """
    
    def __init__(self, window_size: int = config.SMOOTHING_WINDOW_SIZE):
        """
        Initialize the moving average filter.
        
        Args:
            window_size: Number of samples to include in the moving average.
                        Larger values = smoother but more lag.
                        Smaller values = more responsive but jittery.
        """
        self.window_size = window_size
        self.buffer = deque(maxlen=window_size)
    
    def update(self, coords: np.ndarray) -> np.ndarray:
        """
        Add new coordinates and return the smoothed position.
        
        Args:
            coords: New (x, y) coordinates to add to the filter
            
        Returns:
            Smoothed (x, y) coordinates as numpy array
        """
        self.buffer.append(coords.copy())
        
        # Compute average of all values in buffer
        if len(self.buffer) == 0:
            return coords
        
        avg = np.mean(self.buffer, axis=0)
        return avg.astype(np.int32)
    
    def reset(self):
        """Clear the filter buffer (use when face is lost and reacquired)."""
        self.buffer.clear()
    
    @property
    def is_ready(self) -> bool:
        """Check if the filter has enough samples for stable output."""
        return len(self.buffer) >= self.window_size // 2


class PupilSmoother:
    """
    Manages smoothing filters for both eyes.
    
    This class provides a convenient interface for smoothing pupil
    positions for left and right eyes independently.
    """
    
    def __init__(self, window_size: int = config.SMOOTHING_WINDOW_SIZE):
        """
        Initialize smoothers for both eyes.
        
        Args:
            window_size: Number of frames for moving average
        """
        self.left_filter = MovingAverageFilter(window_size)
        self.right_filter = MovingAverageFilter(window_size)
        self.enabled = config.SMOOTHING_ENABLED
    
    def smooth_left(self, coords: np.ndarray) -> np.ndarray:
        """
        Smooth left eye pupil coordinates.
        
        Args:
            coords: Raw (x, y) pupil center coordinates
            
        Returns:
            Smoothed coordinates (or original if smoothing disabled)
        """
        if not self.enabled:
            return coords
        return self.left_filter.update(coords)
    
    def smooth_right(self, coords: np.ndarray) -> np.ndarray:
        """
        Smooth right eye pupil coordinates.
        
        Args:
            coords: Raw (x, y) pupil center coordinates
            
        Returns:
            Smoothed coordinates (or original if smoothing disabled)
        """
        if not self.enabled:
            return coords
        return self.right_filter.update(coords)
    
    def reset(self):
        """Reset both filters (call when face tracking is lost)."""
        self.left_filter.reset()
        self.right_filter.reset()
    
    def toggle(self) -> bool:
        """
        Toggle smoothing on/off.
        
        Returns:
            New state of smoothing (True = enabled)
        """
        self.enabled = not self.enabled
        if not self.enabled:
            self.reset()  # Clear buffers when disabling
        return self.enabled
