"""
tests/test_solver.py
Unit tests for the backtracking solver and board validation.
Run: pytest tests/ -v
"""

import pytest
import copy
from solver.backtracking import SudokuBacktracker

EASY_PUZZLE = [
    [5,3,0,0,7,0,0,0,0],
    [6,0,0,1,9,5,0,0,0],
    [0,9,8,0,0,0,0,6,0],
    [8,0,0,0,6,0,0,0,3],
    [4,0,0,8,0,3,0,0,1],
    [7,0,0,0,2,0,0,0,6],
    [0,6,0,0,0,0,2,8,0],
    [0,0,0,4,1,9,0,0,5],
    [0,0,0,0,8,0,0,7,9],
]

EASY_SOLUTION = [
    [5,3,4,6,7,8,9,1,2],
    [6,7,2,1,9,5,3,4,8],
    [1,9,8,3,4,2,5,6,7],
    [8,5,9,7,6,1,4,2,3],
    [4,2,6,8,5,3,7,9,1],
    [7,1,3,9,2,4,8,5,6],
    [9,6,1,5,3,7,2,8,4],
    [2,8,7,4,1,9,6,3,5],
    [3,4,5,2,8,6,1,7,9],
]

UNSOLVABLE = [
    [5,5,0,0,7,0,0,0,0],  # Two 5s in row 0 — invalid
    [6,0,0,1,9,5,0,0,0],
    [0,9,8,0,0,0,0,6,0],
    [8,0,0,0,6,0,0,0,3],
    [4,0,0,8,0,3,0,0,1],
    [7,0,0,0,2,0,0,0,6],
    [0,6,0,0,0,0,2,8,0],
    [0,0,0,4,1,9,0,0,5],
    [0,0,0,0,8,0,0,7,9],
]

class TestBacktracker:
    def setup_method(self):
        self.solver = SudokuBacktracker()

    def test_solves_easy_puzzle(self):
        board = copy.deepcopy(EASY_PUZZLE)
        result = self.solver.solve(board)
        assert result is True
        assert board == EASY_SOLUTION

    def test_unsolvable_returns_false(self):
        board = copy.deepcopy(UNSOLVABLE)
        result = self.solver.solve(board)
        assert result is False

    def test_already_solved_board(self):
        board = copy.deepcopy(EASY_SOLUTION)
        result = self.solver.solve(board)
        assert result is True
        assert board == EASY_SOLUTION

    def test_valid_board_passes(self):
        assert self.solver.is_valid_board(EASY_SOLUTION) is True

    def test_invalid_board_fails(self):
        bad = copy.deepcopy(EASY_SOLUTION)
        bad[0][0] = bad[0][1]  # Duplicate in row
        assert self.solver.is_valid_board(bad) is False

    def test_empty_board_solvable(self):
        board = [[0]*9 for _ in range(9)]
        result = self.solver.solve(board)
        assert result is True
        assert self.solver.is_valid_board(board) is True

    def test_get_candidates(self):
        board = copy.deepcopy(EASY_PUZZLE)
        candidates = self.solver._get_candidates(board, 0, 2)
        assert 5 not in candidates  # Already in row
        assert 7 not in candidates  # Already in row
        assert 6 not in candidates  # Already in column
