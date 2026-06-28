"""
utils/config.py
Centralized config using python-dotenv.
"""

import os
from dotenv import load_dotenv

class Config:
    def __init__(self, env_path=".env"):
        load_dotenv(dotenv_path=env_path)
        self.model_path     = os.getenv("MODEL_PATH", "data/digit_model.h5")
        self.headless       = os.getenv("HEADLESS", "true").lower() == "true"
        self.keep_browser_open = os.getenv("KEEP_BROWSER_OPEN", "false").lower() == "true"
        self.log_level      = os.getenv("LOG_LEVEL", "INFO")
        self.output_dir     = os.getenv("OUTPUT_DIR", "output")
