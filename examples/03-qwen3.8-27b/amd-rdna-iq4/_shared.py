"""Run a vendor-neutral decode-protocol script (protocol/) with AMD-specific labels.

The protocol scripts are the RTX 5060 Ti tutorial's stateful decode, llama.cpp golden and
llama.cpp performance drivers, kept here so both RDNA targets measure exactly the same boundary.
"""

import argparse
import json
import runpy
import sys
from pathlib import Path

PROTOCOL = Path(__file__).resolve().parent / 'protocol'
ARCHES = ('gfx1201', 'gfx1100')


def split_arch_argument(argv):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--arch', choices=ARCHES, default='gfx1201')
    known, rest = parser.parse_known_args(argv)
    return known.arch, rest


def output_argument(argv):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--output', type=Path)
    return parser.parse_known_args(argv)[0].output


def run_protocol_script(name, argv):
    sys.argv = [str(PROTOCOL / name), *argv]
    if str(PROTOCOL) not in sys.path:
        sys.path.insert(0, str(PROTOCOL))
    runpy.run_path(str(PROTOCOL / name), run_name='__main__')


def relabel_llama_backend(output, arch):
    metadata = output / 'metadata.json'
    report = json.loads(metadata.read_text())
    if report.get('backend') != 'CPU':
        report['backend'] = f'HIP {arch}'
    metadata.write_text(json.dumps(report, indent=2) + '\n')
