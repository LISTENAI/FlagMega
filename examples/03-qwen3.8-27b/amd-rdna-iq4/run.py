"""Execute the compiled native IQ4_XS/Q4_K decoder on an AMD RDNA GPU (see protocol/run.py)."""

import sys

from _shared import run_protocol_script

if __name__ == '__main__':
    run_protocol_script('run.py', sys.argv[1:])
