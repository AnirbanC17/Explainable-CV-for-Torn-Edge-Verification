import numpy as np
import cv2
import streamlit as st
from tempfile import NamedTemporaryFile
from typing import Tuple, Optional
import logging
def extract_torn_edge(contour: np.ndarray, 
                     is_left: bool = True, 
                     x_threshold: float = 0.3, 
                     y_trim_percent: float = 2,
                     min_points: int = 10) -> np.ndarray:
    """
    Extract torn edge from contour with improved error handling and validation.
    
    Args:
        contour: Input contour points
        is_left: True for left edge, False for right edge
        x_threshold: Threshold for x-coordinate filtering (0-1)
        y_trim_percent: Percentage of y-range to trim from top/bottom
        min_points: Minimum required points for valid edge
        
    Returns:
        Sorted torn edge points as numpy array
        
    Raises:
        ValueError: If contour is too small or processing fails
    """
    # Validate inputs
    if not isinstance(contour, np.ndarray):
        raise TypeError("Contour must be a numpy array")
    
    if not 0 < x_threshold < 1:
        raise ValueError("x_threshold must be between 0 and 1")
    
    if not 0 <= y_trim_percent < 50:
        raise ValueError("y_trim_percent must be between 0 and 50")
    
    # Validate contour size
    if len(contour) < min_points:
        raise ValueError(f"Contour too small ({len(contour)} points). Need at least {min_points}.")
    
    # Ensure contour is in correct format (N, 2)
    contour = contour.reshape(-1, 2).astype(np.float32)
    
    # Get bounding box
    x, y, w, h = cv2.boundingRect(contour)
    
    # Filter by x-coordinate based on side
    if is_left:
        torn_points = contour[contour[:, 0] > x + (1 - x_threshold) * w]
        side_name = "left"
    else:
        torn_points = contour[contour[:, 0] < x + x_threshold * w]
        side_name = "right"
    
    # Fallback mechanism with progressive threshold adjustment
    fallback_multiplier = 1.5
    max_attempts = 3
    
    for attempt in range(max_attempts):
        if len(torn_points) >= min_points:
            break
            
        if attempt < max_attempts - 1:  # Don't show warning on last attempt
            st.warning(f"Too few {side_name} side points ({len(torn_points)}). "
                      f"Adjusting threshold (attempt {attempt + 1}/{max_attempts}).")
        
        # Adjust threshold
        adjusted_threshold = x_threshold * (fallback_multiplier ** (attempt + 1))
        
        if is_left:
            torn_points = contour[contour[:, 0] > x + (1 - adjusted_threshold) * w]
        else:
            torn_points = contour[contour[:, 0] < x + adjusted_threshold * w]
    
    # Final validation
    if len(torn_points) < min_points:
        raise ValueError(f"Failed to extract sufficient {side_name} torn edge points. "
                        f"Got {len(torn_points)}, need at least {min_points}.")
    
    # Trim y-extremes
    y_coords = torn_points[:, 1]
    y_min, y_max = np.min(y_coords), np.max(y_coords)
    y_range = y_max - y_min
    
    if y_range > 0:  # Avoid division by zero
        y_trim = y_range * (y_trim_percent / 100.0)
        y_mask = (y_coords > y_min + y_trim) & (y_coords < y_max - y_trim)
        torn_edge = torn_points[y_mask]
    else:
        torn_edge = torn_points
    
    # Final validation after y-filtering
    if len(torn_edge) < min_points:
        st.warning(f"Y-filtering reduced points too much. Using unfiltered {side_name} points.")
        torn_edge = torn_points
    
    # Sort by y-coordinate for consistent ordering
    torn_edge = torn_edge[torn_edge[:, 1].argsort()]
    
    # # Log results
    # st.write(f"**{side_name.capitalize()} torn edge extracted:**")
    # st.write(f"- Points: {len(torn_edge)}")
    # st.write(f"- X-range: {np.ptp(torn_edge[:, 0]):.2f}")
    # st.write(f"- Y-range: {np.ptp(torn_edge[:, 1]):.2f}")
    
    return torn_edge

def preprocess_points(points: np.ndarray) -> np.ndarray:
    
    if not isinstance(points, np.ndarray):
        raise TypeError("Points must be a numpy array")
    
    # Handle 1D arrays
    if points.ndim == 1:
        if len(points) % 2 != 0:
            raise ValueError("1D array length must be even for 2D point conversion")
        st.info("Converting 1D array to 2D points...")
        points = points.reshape(-1, 2)
    
    # Handle (N, 1) arrays that should be (N//2, 2)
    elif points.shape[1] == 1 and points.shape[0] % 2 == 0:
        st.warning("Reshaping (N, 1) array into (N//2, 2)...")
        points = points.reshape(-1, 2)
    
    # Validate final shape
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(f"Cannot convert to valid 2D points. Shape: {points.shape}")
    
    return points.astype(np.float32)

def extract_torn_edges(left_contour: np.ndarray, 
                      right_contour: np.ndarray,
                      save_files: bool = True) -> Tuple[Optional[str], Optional[str]]:
    
    try:        
        # Process left torn edge
        with st.spinner("Extracting left torn edge..."):
            left_torn_edge = extract_torn_edge(left_contour, is_left=True)
            left_torn_edge = preprocess_points(left_torn_edge)
        
        # Process right torn edge  
        with st.spinner("Extracting right torn edge..."):
            right_torn_edge = extract_torn_edge(right_contour, is_left=False)
            right_torn_edge = preprocess_points(right_torn_edge)
        
        if not save_files:
            return left_torn_edge, right_torn_edge
        
        # Save torn edges as .npy files
        try:
            with NamedTemporaryFile(delete=False, suffix="_left_torn.npy") as tmp_left_torn, \
                 NamedTemporaryFile(delete=False, suffix="_right_torn.npy") as tmp_right_torn:
                
                np.save(tmp_left_torn.name, left_torn_edge)
                np.save(tmp_right_torn.name, right_torn_edge)
                
                left_torn_path = tmp_left_torn.name
                right_torn_path = tmp_right_torn.name
                
                st.info(f"Saved torn edges to temporary files:")
                st.code(f"Left: {left_torn_path}")
                st.code(f"Right: {right_torn_path}")
                
                return left_torn_path, right_torn_path
                
        except Exception as e:
            st.error(f"Failed to save torn edges: {str(e)}")
            return None, None
            
    except Exception as e:
        st.error(f"Error extracting torn edges: {str(e)}")
        return None, None
