"""Logging helpers for reqlex."""

import logging
import sys

_LOGGER = logging.getLogger("reqlex")


def setup_logging(verbose: bool) -> None:
    _LOGGER.handlers.clear()
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
    _LOGGER.addHandler(handler)
    _LOGGER.setLevel(logging.DEBUG if verbose else logging.INFO)


def get_logger() -> logging.Logger:
    return _LOGGER
