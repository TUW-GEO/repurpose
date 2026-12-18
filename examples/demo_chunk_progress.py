"""
Demo for the "Chunks" progress bar added to `Img2Ts.calc()`.

`Img2Ts.calc()` reads/writes one `imgbuffer`-sized chunk of images at a
time. Each chunk gets its own fresh "Reading images" and "Writing cells"
bars, which reset to 0% every chunk and never show how many chunks are
left overall. This demo converts a synthetic 30-day image stack in
imgbuffer=5 chunks (6 chunks total) so that gap is visible, and the new
"Chunks: i/6" bar at the bottom tracks the run as a whole.

`Img2Ts.calc()` also logs its own per-image diagnostics (read failures,
resampling/subsetting notices) straight to the console, which can garble
the bars' `\\r` redraws. `repurpose` itself does not do anything about
that; a consuming package that cares can reroute logging through
`tqdm.write()` on its own end, as simulated below with `tqdm_write_logging`.

Run with:
    python examples/demo_chunk_progress.py
"""
import contextlib
import logging
import os
import sys
import tempfile
import time
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from pygeobase.io_base import ImageBase, MultiTemporalImageBase
from pygeobase.object_base import Image
from pygeogrids import BasicGrid, CellGrid
from tqdm import tqdm

# Run against this checkout's src/, not whatever `repurpose` happens to be
# installed in the active environment.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from repurpose.img2ts import Img2Ts  # noqa: E402


class _TqdmLoggingHandler(logging.Handler):
    """Routes log records through `tqdm.write()` instead of stderr directly."""

    def emit(self, record):
        try:
            tqdm.write(self.format(record))
        except Exception:
            self.handleError(record)


@contextlib.contextmanager
def tqdm_write_logging():
    """Route root-logger output through `tqdm.write()` for the duration.

    Illustrates how a package consuming `Img2Ts` can keep its own
    diagnostics readable alongside the progress bars, without `repurpose`
    having to do anything differently itself.
    """
    handler = _TqdmLoggingHandler()
    handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
    root = logging.getLogger()
    root.addHandler(handler)
    try:
        yield
    finally:
        root.removeHandler(handler)

# Slow the synthetic reads down a bit, so the bars are actually watchable
# instead of finishing before a terminal can render them.
READ_DELAY_SECONDS = 0.05


class DemoImageDataset(ImageBase):
    def read(self, timestamp=None):
        time.sleep(READ_DELAY_SECONDS)
        jd = pd.to_datetime(timestamp).to_julian_date() - 2400000.5
        return Image(
            np.array([0.5, 0.5, -0.5, -0.5]),
            np.array([1., -1., 1., -1.]),
            {
                "var1": np.array([10, 20, 30, 40]) + timestamp.day,
                "jd": np.array([jd + 0.2, jd + 0.1, jd + 0.4, jd + 0.3]),
            },
            {"metavar": "value"},
            timestamp=timestamp,
            timekey="jd",
        )

    def write(self, data):
        raise NotImplementedError()

    def flush(self):
        pass

    def close(self):
        pass


class DemoMultiTemporalImageDataset(MultiTemporalImageBase):
    def __init__(self):
        super().__init__("", DemoImageDataset)

    def tstamps_for_daterange(self, start_date, end_date):
        n_days = (end_date - start_date).days + 1
        return [start_date + timedelta(days=i) for i in range(n_days)]


def main():
    input_grid = BasicGrid(
        np.array([0.5, 0.5, -0.5, -0.5]), np.array([1., -1., 1., -1.]),
        gpis=[1, 0, 2, 3])
    target_grid = CellGrid(
        np.array([0.5, 0.5]), np.array([1., -1.]),
        gpis=[1, 0], cells=np.array([1, 0]))

    print(__doc__)
    with tempfile.TemporaryDirectory() as outputpath:
        img2ts = Img2Ts(
            DemoMultiTemporalImageDataset(),
            outputpath,
            datetime(2014, 2, 1), datetime(2014, 3, 2),
            imgbuffer=5,
            input_grid=input_grid, target_grid=target_grid,
            n_proc=1, show_progress_bars=True,
        )
        with tqdm_write_logging():
            img2ts.calc()


if __name__ == "__main__":
    main()
