import logging
from logging.handlers import RotatingFileHandler
import os
import sys

LOGS_DIR = "./logs"
MAX_BYTES = 5 * 1024 * 1024  # 5 MB per log file
BACKUP_COUNT = 3

_LEVEL_COLORS = {
    logging.DEBUG: "\033[36m",     # Cyan
    logging.INFO: "\033[32m",      # Green
    logging.WARNING: "\033[33m",   # Yellow
    logging.ERROR: "\033[31m",     # Red
    logging.CRITICAL: "\033[35m",  # Magenta
}
_RESET = "\033[0m"
_DIM = "\033[2m"

_SHARED_FILE_HANDLERS: dict[str, RotatingFileHandler] = {}
_SHARED_CONSOLE_HANDLER: logging.StreamHandler | None = None


class _ColorFormatter(logging.Formatter):
    """Readable aligned formatter with ANSI colors for interactive terminals."""

    def __init__(self, use_color: bool = True) -> None:
        super().__init__(
            fmt="%(asctime)s | %(levelname)-8s | %(name)-18s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        self.use_color = use_color

    def format(self, record: logging.LogRecord) -> str:
        formatted = super().format(record)
        if not self.use_color:
            return formatted
        color = _LEVEL_COLORS.get(record.levelno, "")
        ts, rest = formatted.split(" | ", 1)
        level_part, tail = rest.split(" | ", 1)
        return f"{_DIM}{ts}{_RESET} | {color}{level_part}{_RESET} | {tail}"


def _get_file_handler(filename: str) -> RotatingFileHandler:
    os.makedirs(LOGS_DIR, exist_ok=True)
    path = os.path.abspath(os.path.join(LOGS_DIR, filename))
    handler = _SHARED_FILE_HANDLERS.get(path)
    if handler is None:
        handler = RotatingFileHandler(
            path,
            maxBytes=MAX_BYTES,
            backupCount=BACKUP_COUNT,
            encoding="utf-8",
        )
        handler.setFormatter(
            logging.Formatter(
                fmt="%(asctime)s | %(levelname)-8s | %(name)-18s | %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        _SHARED_FILE_HANDLERS[path] = handler
    return handler


def _get_console_handler() -> logging.StreamHandler:
    global _SHARED_CONSOLE_HANDLER
    if _SHARED_CONSOLE_HANDLER is None:
        use_color = sys.stderr.isatty() and not os.getenv("NO_COLOR")
        handler = logging.StreamHandler()
        handler.setFormatter(_ColorFormatter(use_color=use_color))
        _SHARED_CONSOLE_HANDLER = handler
    return _SHARED_CONSOLE_HANDLER


def get_logger(
    name: str,
    log_file: str,
    level: int = logging.INFO,
    consolidated_file: str | None = "pipeline.log",
) -> logging.Logger:
    """Create or retrieve a formatted, rotating logger.

    Logs are written to:
    - ``./logs/<log_file>`` (module/phase-specific)
    - ``./logs/<consolidated_file>`` (single chronological timeline, default ``pipeline.log``)
    - Console stderr (with ANSI colors when running in a TTY)
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    if not logger.handlers:
        logger.addHandler(_get_file_handler(log_file))
        if consolidated_file and consolidated_file != log_file:
            logger.addHandler(_get_file_handler(consolidated_file))
        logger.addHandler(_get_console_handler())

    return logger


def log_section(logger: logging.Logger, title: str, char: str = "=") -> None:
    """Log a clean visual section header."""
    bar = char * 16
    logger.info(f"{bar} {title.upper()} {bar}")
