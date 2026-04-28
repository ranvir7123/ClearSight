from __future__ import annotations
"""
logger.py — Centralised logging setup for the ClearSight pipeline.

Call get_logger() from any module to get a shared logger that writes
to both the console and the log file defined in config.py.
"""

import logging
import os
from config import LOG_FILE, LOGS_DIR

# =============================================================================
# SETUP
# =============================================================================

# Ensure the logs/ directory exists before the file handler tries to open it
os.makedirs(LOGS_DIR, exist_ok=True)

# Log format: timestamp | level | message
_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

# Module-level flag so the handlers are only attached once
_logger_initialised = False


# =============================================================================
# PUBLIC INTERFACE
# =============================================================================

def get_logger(name: str = "clearsight") -> logging.Logger:
    """Return the ClearSight logger, initialising handlers on first call.

    Subsequent calls with any name return the same underlying logger so all
    modules share a single log file and consistent formatting.

    Args:
        name: Logger name (visible in the log record if you add %(name)s
              to _LOG_FORMAT). Defaults to "clearsight".

    Returns:
        A configured logging.Logger instance.
    """
    global _logger_initialised

    logger = logging.getLogger(name)

    if _logger_initialised:
        return logger

    logger.setLevel(logging.DEBUG)

    formatter = logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT)

    # -----------------------------------------------------------------
    # File handler — DEBUG and above → logs/clearsight.log
    # -----------------------------------------------------------------
    file_handler = logging.FileHandler(LOG_FILE, mode="a", encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)

    # -----------------------------------------------------------------
    # Console handler — INFO and above → stdout
    # -----------------------------------------------------------------
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    _logger_initialised = True
    return logger


# =============================================================================
# CONVENIENCE HELPERS
# =============================================================================

def log_section(logger: logging.Logger, title: str) -> None:
    """Log a visible section divider to make long log files easier to scan.

    Args:
        logger: The logger instance to write to.
        title:  Section label printed inside the divider line.
    """
    divider = "=" * 60
    logger.info(divider)
    logger.info(f"  {title}")
    logger.info(divider)


def log_config(logger: logging.Logger, cfg: dict) -> None:
    """Log a dictionary of config key/value pairs at DEBUG level.

    Useful for recording the exact settings used for a given run so
    benchmark results can always be traced back to their config.

    Args:
        logger: The logger instance to write to.
        cfg:    Dictionary of config names → values.
    """
    logger.debug("Run configuration:")
    for key, value in cfg.items():
        logger.debug("  %-25s %s", key, value)
