"""Small shared helpers for scripts."""

from __future__ import annotations

import os
import sys
import traceback
from collections.abc import Callable


def run_main(main: Callable[[], object]) -> None:
    """Run a script's `main`, then exit without interpreter finalisation.

    Stopping a streamed Hugging Face dataset early (e.g. `.take(n)`) can leave a pyarrow
    read-ahead in flight on a Python file object. At shutdown that worker waits for the GIL
    while finalisation waits for the worker, and the process hangs forever after all output
    is written (observed on macOS with pyarrow 26). On a cluster that would hold a GPU until
    the job's time limit. All outputs are flushed before we leave, so skipping finalisation
    is safe.
    """
    code = 0
    try:
        main()
    except SystemExit as e:
        if isinstance(e.code, int):
            code = e.code
        elif e.code is not None:
            print(e.code, file=sys.stderr)
            code = 1
    except BaseException:  # noqa: BLE001 - report anything, then exit non-zero
        traceback.print_exc()
        code = 1
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)
