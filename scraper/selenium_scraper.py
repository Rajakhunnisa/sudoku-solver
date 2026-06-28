"""
scraper/selenium_scraper.py
Selenium-based scraper that:
1. Opens a sudoku puzzle page in Chrome
2. Reads the current board state from the DOM
3. Optionally fills in the solved values automatically

Supports: websudoku.com, sudoku.com grid formats
"""

import logging
import time
from typing import Optional, List

logger = logging.getLogger("SudokuSolver.Scraper")

class SudokuScraper:
    def __init__(self, config):
        self.config = config
        self.driver = None

    def _init_driver(self):
        """Initialize Chrome WebDriver with headless option."""
        from selenium import webdriver
        from selenium.webdriver.chrome.options import Options
        from selenium.webdriver.chrome.service import Service

        options = Options()
        if self.config.headless:
            options.add_argument("--headless=new")
        options.add_argument("--no-sandbox")
        options.add_argument("--disable-dev-shm-usage")
        options.add_argument("--window-size=1280,800")
        options.add_argument("--disable-blink-features=AutomationControlled")
        options.add_experimental_option("excludeSwitches", ["enable-automation"])

        self.driver = webdriver.Chrome(options=options)
        self.driver.implicitly_wait(5)
        logger.info("Chrome WebDriver initialized.")

    def scrape_puzzle(self, url: str) -> Optional[List[List[int]]]:
        """
        Navigate to URL and extract the sudoku board.
        Returns 9x9 board or None on failure.
        """
        try:
            self._init_driver()
            self.driver.get(url)
            time.sleep(2)  # Allow page to fully render

            board = self._extract_board_from_dom()
            if board:
                logger.info("Board successfully scraped.")
            return board

        except Exception as e:
            logger.error(f"Scraping error: {e}")
            return None
        finally:
            if not self.config.keep_browser_open:
                self._quit()

    def _extract_board_from_dom(self) -> Optional[List[List[int]]]:
        """
        Generic DOM extraction — tries multiple known sudoku site selectors.
        Sudoku.com uses input elements; websudoku uses table cells.
        """
        from selenium.webdriver.common.by import By

        board = [[0]*9 for _ in range(9)]

        # Strategy 1: Input-based grids (sudoku.com style)
        try:
            cells = self.driver.find_elements(By.CSS_SELECTOR, "input.cell, input[class*='cell'], .cell input")
            if len(cells) == 81:
                for idx, cell in enumerate(cells):
                    val = cell.get_attribute("value") or "0"
                    row, col = divmod(idx, 9)
                    board[row][col] = int(val) if val.isdigit() else 0
                return board
        except Exception:
            pass

        # Strategy 2: Table-based grids (websudoku.com style)
        try:
            cells = self.driver.find_elements(By.CSS_SELECTOR, "td input, table.puzzle input")
            if len(cells) == 81:
                for idx, cell in enumerate(cells):
                    val = cell.get_attribute("value") or "0"
                    row, col = divmod(idx, 9)
                    board[row][col] = int(val) if val.isdigit() else 0
                return board
        except Exception:
            pass

        # Strategy 3: Div-based grids
        try:
            cells = self.driver.find_elements(By.CSS_SELECTOR, "[data-x][data-y]")
            if cells:
                for cell in cells:
                    x = int(cell.get_attribute("data-x"))
                    y = int(cell.get_attribute("data-y"))
                    val = cell.text.strip()
                    board[y][x] = int(val) if val.isdigit() else 0
                return board
        except Exception:
            pass

        logger.warning("Could not extract board from DOM. Site format may not be supported.")
        return None

    def fill_solution(self, board: List[List[int]]):
        """
        Auto-fill solved values back into the browser form using Selenium.
        Only fills cells that were originally empty (value = 0 before solving).
        """
        from selenium.webdriver.common.by import By
        from selenium.webdriver.common.keys import Keys

        logger.info("Auto-filling solution into browser...")
        try:
            cells = self.driver.find_elements(By.CSS_SELECTOR, "input.cell, input[class*='cell']")
            if len(cells) != 81:
                logger.warning("Cannot auto-fill — cell count mismatch.")
                return

            for idx, cell in enumerate(cells):
                row, col = divmod(idx, 9)
                existing = cell.get_attribute("value") or ""
                if not existing.strip():
                    cell.clear()
                    cell.send_keys(str(board[row][col]))
                    time.sleep(0.05)  # Slight delay — avoids bot detection

            logger.info("Solution filled successfully!")
        except Exception as e:
            logger.error(f"Fill error: {e}")

    def _quit(self):
        if self.driver:
            self.driver.quit()
            self.driver = None
