"""
solver/backtracking.py
Core Sudoku solving engine using recursive backtracking.
Time complexity: O(9^m) where m = number of empty cells.
Optimized with constraint propagation (MRV heuristic).
"""

import logging
import copy
from typing import Optional, Tuple, List

logger = logging.getLogger("SudokuSolver.Backtracker")

class SudokuBacktracker:
    def __init__(self):
        self.steps = 0

    def solve(self, board: List[List[int]]) -> bool:
        """
        Solve sudoku in-place using backtracking + MRV heuristic.
        Returns True if solved, False if no solution exists.
        """
        self.steps = 0
        return self._backtrack(board)

    def _backtrack(self, board: List[List[int]]) -> bool:
        self.steps += 1
        empty = self._find_best_empty(board)
        if not empty:
            return True  # No empty cells — solved!

        row, col = empty
        for num in self._get_candidates(board, row, col):
            board[row][col] = num
            if self._backtrack(board):
                return True
            board[row][col] = 0  # Undo

        return False

    def _find_best_empty(self, board) -> Optional[Tuple[int, int]]:
        """
        MRV (Minimum Remaining Values) heuristic:
        Pick the empty cell with fewest valid candidates.
        Reduces search space significantly vs. simple left-to-right scan.
        """
        best = None
        best_count = 10

        for r in range(9):
            for c in range(9):
                if board[r][c] == 0:
                    count = len(self._get_candidates(board, r, c))
                    if count < best_count:
                        best_count = count
                        best = (r, c)
                        if count == 1:
                            return best  # Can't do better
        return best

    def _get_candidates(self, board, row: int, col: int) -> List[int]:
        """Return list of valid numbers for a given cell."""
        used = set()
        # Row
        used.update(board[row])
        # Column
        used.update(board[r][col] for r in range(9))
        # 3x3 box
        br, bc = (row // 3) * 3, (col // 3) * 3
        for r in range(br, br + 3):
            for c in range(bc, bc + 3):
                used.add(board[r][c])
        return [n for n in range(1, 10) if n not in used]

    def is_valid_board(self, board: List[List[int]]) -> bool:
        """Validate a completed or partial board."""
        for i in range(9):
            row = [x for x in board[i] if x != 0]
            col = [board[r][i] for r in range(9) if board[r][i] != 0]
            if len(row) != len(set(row)) or len(col) != len(set(col)):
                return False
        for br in range(0, 9, 3):
            for bc in range(0, 9, 3):
                box = []
                for r in range(br, br + 3):
                    for c in range(bc, bc + 3):
                        if board[r][c] != 0:
                            box.append(board[r][c])
                if len(box) != len(set(box)):
                    return False
        return True

    def print_board(self, board: List[List[int]]):
        """Pretty-print the sudoku board."""
        print("+" + "-"*7 + "+" + "-"*7 + "+" + "-"*7 + "+")
        for i, row in enumerate(board):
            if i > 0 and i % 3 == 0:
                print("+" + "-"*7 + "+" + "-"*7 + "+" + "-"*7 + "+")
            row_str = "| "
            for j, val in enumerate(row):
                row_str += (str(val) if val != 0 else ".") + " "
                if j % 3 == 2 and j < 8:
                    row_str += "| "
            print(row_str + "|")
        print("+" + "-"*7 + "+" + "-"*7 + "+" + "-"*7 + "+")
        logger.debug(f"Solved in {self.steps} backtracking steps.")
