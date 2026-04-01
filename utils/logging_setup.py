"""Structured logging with Loguru."""
import sys
from loguru import logger
from config.settings import get_settings

def setup_logging():
    settings = get_settings()
    logger.remove()
    logger.add(sys.stderr, level=settings.log_level,
        format="<green>{time:HH:mm:ss.SSS}</green> | <level>{level: <8}</level> | "
               "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> — <level>{message}</level>",
        colorize=True)
    logger.add("logs/masis_{time:YYYY-MM-DD}.log", rotation="10 MB", retention="7 days", level="DEBUG")
    return logger
