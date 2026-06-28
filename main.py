"""
Sudoku Solver — ML + Selenium
==============================
Detects sudoku puzzles from images or web pages,
recognizes digits using a CNN model, solves using
backtracking, and optionally auto-fills via Selenium.

Author: Rajakhunnisa Shaik
"""

import argparse
import logging
from utils.logger import setup_logger
from utils.config import Config

def main():
    setup_logger()
    logger = logging.getLogger("SudokuSolver")

    parser = argparse.ArgumentParser(description="Sudoku Solver — ML + Selenium")
    parser.add_argument("--mode", choices=["image", "web", "demo"], default="demo",
                        help="image: solve from image file | web: scrape and solve | demo: run built-in demo")
    parser.add_argument("--input", type=str, help="Path to sudoku image (for image mode)")
    parser.add_argument("--url", type=str, help="URL of sudoku puzzle page (for web mode)")
    parser.add_argument("--autofill", action="store_true", help="Auto-fill solved puzzle via Selenium")
    parser.add_argument("--train", action="store_true", help="Train the digit recognition model")
    args = parser.parse_args()

    config = Config()

    if args.train:
        logger.info("Training digit recognition model...")
        from model.trainer import ModelTrainer
        trainer = ModelTrainer(config)
        trainer.train()
        return

    if args.mode == "demo":
        logger.info("Running demo mode...")
        from solver.backtracking import SudokuBacktracker
        demo_puzzle = [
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
        solver = SudokuBacktracker()
        print("\n📋 Original Puzzle:")
        solver.print_board(demo_puzzle)
        if solver.solve(demo_puzzle):
            print("\n✅ Solved Puzzle:")
            solver.print_board(demo_puzzle)
        else:
            print("❌ No solution found.")
        return

    if args.mode == "image":
        if not args.input:
            logger.error("Please provide --input path for image mode.")
            return
        from model.digit_recognizer import DigitRecognizer
        from model.board_extractor import BoardExtractor
        from solver.backtracking import SudokuBacktracker

        extractor = BoardExtractor()
        recognizer = DigitRecognizer(config)
        solver = SudokuBacktracker()

        logger.info(f"Processing image: {args.input}")
        grid_image = extractor.extract(args.input)
        board = recognizer.recognize_board(grid_image)
        print("\n📋 Recognized Puzzle:")
        solver.print_board(board)
        if solver.solve(board):
            print("\n✅ Solved:")
            solver.print_board(board)

    if args.mode == "web":
        if not args.url:
            logger.error("Please provide --url for web mode.")
            return
        from scraper.selenium_scraper import SudokuScraper
        from solver.backtracking import SudokuBacktracker

        scraper = SudokuScraper(config)
        solver = SudokuBacktracker()

        logger.info(f"Scraping puzzle from: {args.url}")
        board = scraper.scrape_puzzle(args.url)
        if board:
            print("\n📋 Scraped Puzzle:")
            solver.print_board(board)
            if solver.solve(board):
                print("\n✅ Solved:")
                solver.print_board(board)
                if args.autofill:
                    scraper.fill_solution(board)

if __name__ == "__main__":
    main()
