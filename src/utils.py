import os
import sys
import logging

def get_project_root() -> str:
    """
    Returns the absolute path to the project root directory.
    """
    # Assuming this file is inside src/
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def setup_directories():
    """
    Ensures all standard project directories exist.
    """
    root = get_project_root()
    dirs = ['dataset', 'models', 'output', 'powerbi', 'screenshots', 'notebook', 'src']
    for d in dirs:
        dir_path = os.path.join(root, d)
        if not os.path.exists(dir_path):
            os.makedirs(dir_path)
            print(f"Created directory: {dir_path}")

def get_logger(name: str = "FraudDetection") -> logging.Logger:
    """
    Creates and returns a configured logger printing to console.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        
        # Console handler
        c_handler = logging.StreamHandler(sys.stdout)
        c_handler.setLevel(logging.INFO)
        
        # Formatter
        formatter = logging.Formatter(
            '[%(asctime)s] %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        c_handler.setFormatter(formatter)
        
        logger.addHandler(c_handler)
    return logger
