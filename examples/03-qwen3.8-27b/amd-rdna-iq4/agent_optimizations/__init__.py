"""RDNA IQ4 kernel replacements for the Qwen3.8-27B decode tutorial.

``install()`` puts this package's templates in front of FlagMega's for the
current process, the same mechanism as the NVIDIA tutorial's
``agent_optimizations``. With ``q8_activations`` the native IQ4_XS GEMVs
quantize each call's activation once per CTA to q8_1 (round-to-nearest-even
int8, one fp16 scale per 32 values; the NVIDIA tutorial's ``q8_1_rne``
contract and llama.cpp's MMVQ activations) in LDS and dot it with
``v_dot4_i32_iu8``. Q4_K and every other projection keep the default path.

The IQ4_XS gate+up GEMVs also take their 8-row tiles from a dynamic queue
over the whole output, so blocks that stream slower DRAM pages take fewer
tiles. A call uses the queue only when FlagMega grants it its own counter
(a grid-wide barrier fences every execution of the call), global-row
addressing (gate, up and the result are addressable by every block) and
publication (a grid-wide barrier follows the call before any later statement,
so rows written for other blocks are visible before they are read); any other
call keeps its static tiles. Every row is still dotted once by one tile
in the same order, so results are bitwise; ``FLAGMEGA_AMD_TILE_QUEUE=0``
disables it.
"""

import os
from math import prod
from pathlib import Path

from jinja2 import ChoiceLoader, FileSystemLoader
from flagmega.codegen.triton import tir_package
from flagmega.codegen.triton.templates import TritonTemplateRegistry

ROOT = Path(__file__).parent / 'templates'


class RdnaIQ4Registry(TritonTemplateRegistry):

    def __init__(self):
        super().__init__()
        self.environment.loader = ChoiceLoader([FileSystemLoader(str(ROOT)), self.environment.loader])

    def resolve(self, spec):
        for path in self.candidates(spec):
            if (ROOT / path).is_file():
                return path
        return super().resolve(spec)

    def counter_slots(self, platform, architecture):
        if platform != 'amd' or architecture not in ('gfx1201', 'gfx1100'):
            return 0
        return 0 if os.environ.get('FLAGMEGA_AMD_TILE_QUEUE', '1') == '0' else 1

    def counter_families(self, platform, architecture):
        return frozenset({'matmul_glu'})

    def render(self, template_name, context):
        prefetch = os.environ.get('FLAGMEGA_AMD_Q8_PREFETCH_KB')
        if prefetch is not None:
            context = {**context, 'q8_weight_prefetch_kb': int(prefetch)}
        context = {**context, 'render_calls': [_with_q8_names(call) for call in context.get('render_calls', ())]}
        plans = _tile_queue_plans(context)
        if plans:
            context = {**context, 'native_gguf_tile_queue': plans, 'glu_dot_rows': QUEUE_ROWS}
        return super().render(template_name, context)


QUEUE_ROWS = 8
# Claims beyond an even share of tiles, so a block on fast pages can take more.
QUEUE_SPARE_STEPS = 7
# Locals the q8 prologue adds to a call function, next to the call's own
# template locals (call.local_names) and parameters.
Q8_LOCALS = ('q8_main_groups', 'q8_words', 'q8_scales', 'q8_tail_words', 'q8_tail_scales', 'q8_prefetch_row',
             'q8_up_prefetch_row')


def _with_q8_names(call):
    """The call with q8 prologue locals that none of its parameters or locals use."""
    if call.get('family') not in ('matmul_glu', 'block_fp8'):
        return call
    taken = {*map(str, call.get('arguments', ())), *dict(call.get('local_names') or {}).values()}
    names = {}
    for name in Q8_LOCALS:
        candidate, suffix = name, 0
        while candidate in taken:
            suffix += 1
            candidate = f'{name}_{suffix}'
        taken.add(candidate)
        names[name] = candidate
    arguments = ', '.join(names[name] for name in Q8_LOCALS[1:5] + Q8_LOCALS[:1])
    return {**call, 'q8_names': names, 'native_activation_arguments': arguments}


def _tile_queue_plans(context):
    """Per-call tile-queue plans for the IQ4_XS gate+up GEMVs that may use one.

    A call qualifies only with its own grid-fenced counter (``counter_base``),
    global-row addressing of gate, up and the result (``global_rows``) and
    grid-wide publication of its writes (``writes_published``), all
    established by FlagMega from the selected TIR and buffer ABIs.
    """
    if not context.get('counter_slots'):
        return {}
    hierarchy = tuple(int(value) for value in context.get('mesh_hierarchy', ()))
    programs = prod(int(value) for value in context['grid'])
    # The queue's first tile is shard_index = shard_y * extent_x + shard_x, so
    # the block mesh must be the whole launch grid.
    if len(hierarchy) != 2 or ''.join(context.get('mesh_levels', 'bb')) != 'bb' or prod(hierarchy) != programs:
        return {}
    plans = {}
    for call in context.get('render_calls', ()):
        if (call.get('family') != 'matmul_glu' or call.get('weight_encoding') != 'IQ4_XS'
                or call.get('counter_base') is None or not call.get('global_rows')
                or not call.get('writes_published')):
            continue
        tiles = -(-int(call['global_rows']['total']) // QUEUE_ROWS)
        steps = -(-tiles // programs) + QUEUE_SPARE_STEPS
        # Each execution makes programs * (steps - 1) claims; the last claimer
        # returns the call's counter to zero before the fencing barrier.
        plans[str(call['symbol'])] = {
            'rows': QUEUE_ROWS, 'programs': programs, 'tiles': tiles, 'steps': steps,
            'claims': programs * (steps - 1),
        }
    return plans


def install(*, q8_activations=True):
    if q8_activations:
        tir_package.TritonTemplateRegistry = RdnaIQ4Registry
