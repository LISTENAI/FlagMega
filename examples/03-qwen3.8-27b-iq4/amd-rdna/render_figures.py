"""Build the README figures from measured benchmark runs (flagmega-developer figure contract).

Each ``--runs ARCH=DIR`` names one GPU's measurement directory written by the
interleaved FlagMega / llama.cpp protocol in README.md ("Figures"): for every
round r and workload w, ``fm-{w}-r{r}.json`` (benchmark.py) and
``llama-{w}-r{r}/metadata.json`` (llama_performance.py). The script

1. writes ``figures/data/backend-comparison.json``: every run's median, its
   source file pin and the build identity (the audited summary);
2. writes ``figures/sources/*.json``: the render inputs, pinned to that summary
   and bound to the skill's maintained figure templates;
3. renders the SVGs with ``flagmega.optimize.render.workspace``.

Run it from the repository root. No value is estimated: a bar is the median of
the measured round medians, its interval the smallest and largest round median.
"""

import argparse
import hashlib
import json
import statistics
import subprocess
import sys
from pathlib import Path

from flagmega.optimize.render.workspace import template_binding

EXAMPLE = Path(__file__).resolve().parent
REPO = EXAMPLE.parents[2]
FIGURES = EXAMPLE / 'figures'
GPUS = {'gfx1201': 'Radeon AI PRO R9700 (gfx1201)', 'gfx1100': 'Radeon PRO W7900 (gfx1100)'}
WORKLOADS = {'synthetic32': 'Synthetic32', 'chinese64': 'Chinese64'}
LLAMA = 'llama.cpp 4413a19 (HIP)'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, ensure_ascii=False) + '\n')
    return path


def collect(arch, directory, rounds):
    """Every round of both frameworks and workloads on one GPU, with its source pins."""
    runs = []
    for workload in WORKLOADS:
        for index in range(1, rounds + 1):
            ours = directory / f'fm-{workload}-r{index}.json'
            theirs = directory / f'llama-{workload}-r{index}' / 'metadata.json'
            report, reference = json.loads(ours.read_text()), json.loads(theirs.read_text())
            comparison = report['llama_comparison']
            if not report['finite'] or not comparison['accepted']:
                raise SystemExit(f'{ours}: the numerical gate did not pass; no timing is reported')
            runs.append({
                'id': f'fm-{arch}-{workload}-r{index}', 'gpu': arch, 'workload': workload, 'round': index,
                'framework': 'FlagMega', 'median_ms': report['median_ms'], 'latency_ms': report['latency_ms'],
                'tokens_per_second': 1000.0 / report['median_ms'], 'steps': report['steps'],
                'repeats': report['repeats'], 'measurement': report['measurement'],
                'artifact_source_sha256': report['source_sha256'], 'device': report['gpu'],
                'launch_admission': report['resource_report'].get('launch_admission'),
                'numerical_gate': {
                    'finite': report['finite'], 'accepted': comparison['accepted'],
                    'required_generated_prefix': comparison['required_generated_prefix'],
                    'token_agreement': comparison['token_agreement'], 'near_tie': comparison['near_tie'],
                },
                'source': {'file': ours.name, 'sha256': sha256(ours)},
            })
            runs.append({
                'id': f'llama-{arch}-{workload}-r{index}', 'gpu': arch, 'workload': workload, 'round': index,
                'framework': LLAMA, 'median_ms': reference['median_ms'],
                'tokens_per_second': 1000.0 / reference['median_ms'], 'steps': reference['steps'],
                'repeats': reference['repeats'], 'measurement': reference['measurement'],
                'llama_commit': reference['llama_commit'], 'backend': reference['backend'],
                'source': {'file': f'llama-{workload}-r{index}/metadata.json', 'sha256': sha256(theirs)},
            })
    return runs


def backend_source(data_path, data):
    rows, scenarios = [], []
    for arch, gpu in GPUS.items():
        for workload, name in WORKLOADS.items():
            scenario = f'{gpu.split(" (")[0]}, {name}'
            scenarios.append(scenario)
            for framework in ('FlagMega', LLAMA):
                runs = [run for run in data['runs']
                        if (run['gpu'], run['workload'], run['framework']) == (arch, workload, framework)]
                if not runs:
                    rows.append({'scenario': scenario, 'label': framework, 'value': None,
                                 'reason': 'not measured'})
                    continue
                values = [run['tokens_per_second'] for run in runs]
                rows.append({'scenario': scenario, 'label': framework, 'value': round(statistics.median(values), 3),
                             'low': round(min(values), 3), 'high': round(max(values), 3), 'status': 'measured',
                             'measurement_ids': [run['id'] for run in runs]})
    return {
        'schema_version': 1, 'synthetic': False, 'title': 'Decode throughput, batch 1',
        'kind': 'bar', 'group_by': 'scenario', 'metric': 'Decode throughput', 'unit': 'tokens/s',
        'cohort': ('Qwen3.8-27B IQ4_XS-pure GGUF, greedy batch-1 decode, one GPU (performance level and software per '
                   'GPU in figures/data); host clock '
                   'around decode, GPU greedy and one CPU token per step, for both frameworks.'),
        'x_axis': 'scenario',
        'uncertainty_method': ('Interleaved FlagMega / llama.cpp rounds of three repeats each; the bar is the '
                               'median of the round medians, the interval spans the smallest and largest.'),
        'provenance': [{'path': str(Path('..') / 'data' / data_path.name), 'sha256': sha256(data_path)}],
        'scenarios': scenarios, 'frameworks': ['FlagMega', LLAMA], 'rows': rows,
        'template_binding': template_binding('backends'),
    }


def pending_source(title, kind, chart_role, label, reason, data_path):
    return {
        'schema_version': 1, 'synthetic': False, 'title': title, 'kind': kind, 'chart_role': chart_role,
        'metric': 'Device time', 'unit': 'ns', 'cohort': 'Qwen3.8-27B IQ4_XS decode megakernel on RDNA',
        'pending_only': True, 'pending_reason': reason,
        'provenance': [{'path': str(Path('..') / 'data' / data_path.name), 'sha256': sha256(data_path)}],
        'rows': [{'label': label, 'value': None, 'reason': reason}],
    }


def render(source, output):
    subprocess.run([sys.executable, '-m', 'flagmega.optimize.render.workspace', str(source), '--output', str(output)],
                   check=True, cwd=REPO)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--runs', action='append', required=True, metavar='ARCH=DIR',
                        help='measurement directory of one GPU (gfx1201 / gfx1100)')
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--build', type=Path, action='append', default=[], metavar='ARCH=BUILD_JSON',
                        help='build.json of the measured artifact on that GPU (compile.py)')
    parser.add_argument('--environment', action='append', default=[], metavar='ARCH=JSON',
                        help='environment record of one GPU (default: environment.json in its --runs directory, '
                             'written by measure_rounds.py)')
    args = parser.parse_args()
    runs, builds, environments = [], {}, {}
    overrides = dict(item.split('=', 1) for item in args.environment)
    run_archs = [item.split('=', 1)[0] for item in args.runs]
    for arch, record in overrides.items():
        if arch not in run_archs:
            parser.error(f'--environment {arch} names no --runs GPU')
        if not Path(record).is_file():
            parser.error(f'--environment {arch}: no such file {record}')
    for item in args.runs:
        arch, directory = item.split('=', 1)
        if arch not in GPUS:
            parser.error(f'unknown GPU {arch!r}')
        runs.extend(collect(arch, Path(directory), args.rounds))
        record = Path(overrides.get(arch, Path(directory) / 'environment.json'))
        # Recorded by measure_rounds.py; absent means not recorded, never assumed.
        environments[arch] = json.loads(record.read_text()) if record.is_file() else None
        if environments[arch] is not None and environments[arch].get('gpu_arch') != arch:
            parser.error(f'the environment record of {arch} describes {environments[arch].get("gpu_arch")}')
    for item in map(str, args.build):
        arch, path = item.split('=', 1)
        report = json.loads(Path(path).read_text())
        builds[arch] = {key: report.get(key) for key in (
            'target', 'mesh', 'q8_activations', 'q8_activation_calls', 'semantic_hash',
            'generated_source_sha256', 'compiler_source_sha256', 'artifact_verified')}
    data = {
        'schema': 'flagmega.backend-measurements/v1',
        'checkpoint': {'file': 'qwen3.8-27b-IQ4_XS-pure.gguf',
                       'sha256': 'ea5a3c45d407f9b9e5d2c0d647f0ea600f486f6b86b92b56d0823ba073dae675'},
        'environment': environments,
        'builds': builds, 'runs': runs,
    }
    data_path = write_json(FIGURES / 'data' / 'backend-comparison.json', data)
    reason = ('No per-operator capture exists for the RDNA megakernel yet: it runs as one cooperative grid, and '
              'FlagMega\'s TIR call trace records the NVIDIA globaltimer only.')
    sources = {
        'backend-comparison': backend_source(data_path, data),
        'graph-trace': pending_source('Decode-step kernel timeline', 'timeline', 'full_model_timeline',
                                      'Executed TIR kernel invocations', reason, data_path),
        'operator-latency': pending_source('Device time per operator family', 'bar', 'graph_operator_latency',
                                           'Operator families', reason, data_path),
    }
    for name, source in sources.items():
        path = write_json(FIGURES / 'sources' / f'{name}.json', source)
        render(path, FIGURES / f'{name}.svg')


if __name__ == '__main__':
    main()
