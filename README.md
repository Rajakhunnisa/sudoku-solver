# 🧩 Sudoku Solver — Machine Learning + Selenium

> Detects sudoku puzzles from images or live web pages, recognizes digits using a CNN trained on MNIST, solves with optimized backtracking, and auto-fills solutions via Selenium automation.

---

## 📌 Overview

This project combines **computer vision**, **deep learning**, and **browser automation** into a complete end-to-end sudoku solving pipeline:

| Stage | Technology | What it does |
|---|---|---|
| Grid Detection | OpenCV | Finds and perspective-warps sudoku grid from image |
| Digit Recognition | CNN (TensorFlow/Keras) | Classifies digits 0-9 per cell (~99.2% accuracy) |
| Puzzle Solving | Backtracking + MRV | Solves any valid puzzle in milliseconds |
| Web Automation | Selenium + ChromeDriver | Scrapes live puzzles and auto-fills the solution |

---

## ✨ Features

- **Image-to-Solution pipeline** — point at any sudoku image and get a solved overlay
- **CNN digit recognizer** trained on MNIST with real-world augmentation (rotation, shift, zoom)
- **Perspective correction** — handles tilted/angled photos using homographic transform
- **MRV-optimized backtracking** — solves even hard puzzles in under 10ms
- **Selenium web scraper** — reads live puzzle grids from supported sudoku websites
- **Auto-fill mode** — types the solution directly into the browser form
- **Adaptive thresholding** — works under varied lighting conditions
- **Modular skill architecture** — easily add support for new websites

---

## 🗂️ Project Structure

```
sudoku-solver/
├── main.py                    # Entry point (image / web / demo modes)
├── model/
│   ├── board_extractor.py     # OpenCV grid detection + perspective warp
│   ├── digit_recognizer.py    # CNN-based digit classification
│   └── trainer.py             # MNIST training pipeline with augmentation
├── solver/
│   ├── backtracking.py        # Recursive solver with MRV heuristic
│   └── visualizer.py          # Overlay solution onto original image
├── scraper/
│   └── selenium_scraper.py    # Selenium DOM scraper + auto-fill
├── utils/
│   ├── config.py              # .env-based configuration
│   └── logger.py              # Structured logging
├── tests/
│   └── test_solver.py         # Pytest unit tests
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### 1. Clone and set up
```bash
git clone https://github.com/Rajakhunnisa/sudoku-solver.git
cd sudoku-solver
python -m venv venv
source venv/bin/activate   # Mac/Linux
venv\Scripts\activate      # Windows
pip install -r requirements.txt
```

### 2. Copy config
```bash
cp .env.example .env
```

### 3. Train the digit recognition model
```bash
python main.py --train
```

### 4. Run demo (no setup needed)
```bash
python main.py --mode demo
```

### 5. Solve from image
```bash
python main.py --mode image --input path/to/sudoku.jpg
```

### 6. Scrape and solve from web
```bash
python main.py --mode web --url https://sudoku.com --autofill
```

---

## 🧠 How It Works

### Stage 1 — Grid Extraction (OpenCV)
1. Convert image to grayscale
2. Apply Gaussian blur to reduce noise
3. Adaptive threshold → binary image
4. Find contours → locate largest quadrilateral (the grid)
5. Perspective transform → flat 450×450 top-down view

### Stage 2 — Digit Recognition (CNN)
1. Split 450×450 grid into 81 cells (50×50 each)
2. Per cell: adaptive threshold → noise removal → resize to 28×28
3. CNN predicts digit (0 = empty, 1-9 = digit)
4. Confidence threshold at 70% — low confidence → treat as empty

### Stage 3 — Solving (Backtracking + MRV)
1. Find empty cell with fewest valid candidates (MRV heuristic)
2. Try each candidate → recurse
3. If contradiction → backtrack (undo last choice)
4. Repeat until all 81 cells filled

### Stage 4 — Output
- **Image mode:** overlay green digits on original image → save PNG
- **Web mode:** type solution into browser cells via Selenium

---

## 📊 Model Performance

| Metric | Value |
|---|---|
| Training dataset | MNIST (60,000 samples) |
| Augmentation | Rotation ±10°, shift ±10%, zoom ±10% |
| Validation accuracy | ~99.2% |
| Inference time (81 cells) | < 200ms |
| Solver time (hard puzzle) | < 10ms |

---

## 🧪 Running Tests

```bash
pytest tests/ -v
```

---

## 🛠️ Tech Stack

- **Python 3.10+**
- **TensorFlow / Keras** — CNN model training and inference
- **OpenCV** — image processing, grid detection, perspective transform
- **Selenium 4** — browser automation and DOM scraping
- **NumPy** — numerical operations on image arrays
- **python-dotenv** — environment-based configuration
- **pytest** — unit testing

---

## 🔮 Roadmap

- [ ] Flask/FastAPI web interface for browser-based solving
- [ ] Real-time webcam sudoku detection
- [ ] Support for more sudoku websites
- [ ] Docker containerization
- [ ] Mobile app integration (React Native)

---

## 📄 License

MIT License

---

## 👤 Author

**Rajakhunnisa Shaik**
MS Computer Science — Texas Tech University
[LinkedIn](https://linkedin.com/in/rajakhunnisas) | [GitHub](https://github.com/Rajakhunnisa)
