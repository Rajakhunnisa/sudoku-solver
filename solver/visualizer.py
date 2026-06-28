"""
solver/visualizer.py
Overlays the solved digits onto the original sudoku image.
Uses OpenCV to draw green numbers in empty cells.
"""

import cv2
import numpy as np
import logging
from typing import List

logger = logging.getLogger("SudokuSolver.Visualizer")

class SolutionVisualizer:
    def overlay_solution(
        self,
        original_image: np.ndarray,
        original_board: List[List[int]],
        solved_board: List[List[int]],
        output_path: str = "output/solved.png"
    ):
        """
        Draw solved digits (green) over the original puzzle image.
        Only draws digits that were originally empty (not given).
        """
        import os
        os.makedirs("output", exist_ok=True)

        result = original_image.copy()
        h, w = result.shape[:2]
        cell_h, cell_w = h // 9, w // 9

        for row in range(9):
            for col in range(9):
                if original_board[row][col] == 0:  # Was empty — draw solution
                    digit = str(solved_board[row][col])
                    x = col * cell_w + cell_w // 4
                    y = row * cell_h + cell_h * 3 // 4

                    cv2.putText(
                        result, digit,
                        (x, y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        fontScale=0.9,
                        color=(0, 180, 0),   # Green
                        thickness=2,
                        lineType=cv2.LINE_AA
                    )

        cv2.imwrite(output_path, result)
        logger.info(f"Solution overlay saved to {output_path}")
        return result
