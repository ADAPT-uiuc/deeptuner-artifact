"""Tee-to-file logging setup, used by train.py."""

import logging
import sys


class TeeStream:
    """Tees a stream (stdout/stderr) to a log file, skipping tqdm's \\r-updated lines."""

    def __init__(self, stream, path):
        self.stream = stream
        self.file = open(path, 'a')

    def write(self, data):
        self.stream.write(data)
        if '\r' not in data:
            self.file.write(data)
            self.file.flush()

    def flush(self):
        self.stream.flush()
        self.file.flush()

    def isatty(self):
        return self.stream.isatty()


def setup_tee_logging(log_file: str) -> None:
    """Tee sys.stderr to log_file and install one root StreamHandler, so a later logging.basicConfig() does nothing."""
    sys.stderr = TeeStream(sys.stderr, log_file)

    fmt = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.handlers.clear()
    handler = logging.StreamHandler()  # uses sys.stderr (the tee) at emit time
    handler.setFormatter(fmt)
    root.addHandler(handler)
