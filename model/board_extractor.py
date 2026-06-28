"""
model/board_extractor.py
Extracts and warps the sudoku grid from a raw image using:
- Canny edge detection
- Contour detection for largest quadrilateral
- Perspective transform (bird's eye view correction)
"""

import cv2
import numpy as np
import logging
from typing import Optional

logger = logging.getLogger("SudokuSolver.BoardExtractor")

class BoardExtractor:
    def extract(self, image_path: str) -> np.ndarray:
        """
        Full pipeline: load → preprocess → find grid → warp perspective.
        Returns a 450x450 top-down view of the sudoku grid.
        """
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"Cannot load image: {image_path}")

        preprocessed = self._preprocess(image)
        corners = self._find_grid_corners(preprocessed)

        if corners is None:
            logger.warning("Grid corners not found. Using full image.")
            return cv2.resize(image, (450, 450))

        warped = self._perspective_transform(image, corners)
        logger.info("Grid extracted and perspective-corrected.")
        return warped

    def _preprocess(self, image: np.ndarray) -> np.ndarray:
        """Convert to grayscale, blur, and apply adaptive threshold."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (9, 9), 0)
        thresh = cv2.adaptiveThreshold(
            blurred, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 11, 2
        )
        return thresh

    def _find_grid_corners(self, thresh: np.ndarray) -> Optional[np.ndarray]:
        """
        Find the 4 corners of the sudoku grid.
        Strategy: find the largest rectangular contour in the image.
        """
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None

        # Sort by area descending — sudoku grid is the largest rectangle
        contours = sorted(contours, key=cv2.contourArea, reverse=True)

        for contour in contours[:5]:
            perimeter = cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
            if len(approx) == 4:
                return approx.reshape(4, 2).astype(np.float32)

        return None

    def _perspective_transform(self, image: np.ndarray, corners: np.ndarray) -> np.ndarray:
        """
        Apply bird's-eye view correction using perspective transform.
        Maps the 4 detected corners to a perfect 450x450 square.
        """
        # Order corners: top-left, top-right, bottom-right, bottom-left
        ordered = self._order_corners(corners)

        dst = np.array([
            [0, 0], [449, 0], [449, 449], [0, 449]
        ], dtype=np.float32)

        matrix = cv2.getPerspectiveTransform(ordered, dst)
        warped = cv2.warpPerspective(image, matrix, (450, 450))
        return warped

    def _order_corners(self, corners: np.ndarray) -> np.ndarray:
        """Order corners as: top-left, top-right, bottom-right, bottom-left."""
        ordered = np.zeros((4, 2), dtype=np.float32)
        s = corners.sum(axis=1)
        ordered[0] = corners[np.argmin(s)]   # top-left: smallest sum
        ordered[2] = corners[np.argmax(s)]   # bottom-right: largest sum
        diff = np.diff(corners, axis=1)
        ordered[1] = corners[np.argmin(diff)]  # top-right: smallest diff
        ordered[3] = corners[np.argmax(diff)]  # bottom-left: largest diff
        return ordered
