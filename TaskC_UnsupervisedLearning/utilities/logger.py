import torch
from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import logging
import sys

def setup_logger(log_dir: Path,console_verbosity:str , log_name: str = "training.log",enable_file = True):
    """
    Initializes and configures a logger for training or workflow monitoring.

    Args:
        log_dir (Path): Directory where the log file will be stored. Created if it doesn't exist.
        console_verbosity (str): Verbosity level for console output. Accepts:
            - "none": disables console logging (sets level above CRITICAL)
            - "all": enables full debug-level logging
            - any other value defaults to INFO-level logging
        log_name (str, optional): Name of the log file to create. Defaults to "training.log".
        enable_file (bool, optional): If True, enables logging to file. Defaults to True.

    Returns:
        logging.Logger: Configured logger instance named "Trainer" with attached handlers.
    """

    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / log_name

    logger = logging.getLogger("Trainer")
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()

    # Always add file handler (UTF-8 for emoji safety)
    if enable_file:
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)
        file_fmt = logging.Formatter("%(asctime)s - %(message)s")
        file_handler.setFormatter(file_fmt)
        logger.addHandler(file_handler)
    
    console_handler = logging.StreamHandler(sys.stdout)
    if console_verbosity == "none":
        console_handler.setLevel(51)
    elif console_verbosity == "all":
        console_handler.setLevel(logging.DEBUG)
    else: console_handler.setLevel(logging.INFO)
    console_fmt = logging.Formatter("%(message)s")
    console_handler.setFormatter(console_fmt)
    logger.addHandler(console_handler)
    
    return logger


def get_report(
    y_true: torch.Tensor,
    y_pred: torch.Tensor,
    average: str = 'macro',
    target_names: list[str] = None,
):
    """
    Generates and logs/prints a classification report and confusion matrix.
    """
    # Convert lists to tensors if needed
    if isinstance(y_true, list): y_true = torch.tensor(y_true)
    if isinstance(y_pred, list): y_pred = torch.tensor(y_pred)

    if not target_names:
        num_class = len(torch.unique(y_true))
        target_names = [str(i) for i in range(num_class)]

    f1 = f1_score(y_true, y_pred, zero_division=0, average=average)
    report = classification_report(y_true, y_pred, target_names=target_names, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)

    msg = (
        f"\n--- Validation Report ---\n"
        #f"F1 Score ({average}): {f1:.4f}\n\n"
        f"Classification Report:\n{report}\n"
        f"Confusion Matrix:\n{cm}\n"
        f"-------------------------\n"
    )

    return f1, msg