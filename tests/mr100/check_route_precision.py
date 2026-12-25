# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Check rounding before route weighting on an MR100 with a trusted MMA bundle."""

import argparse
import ctypes
from pathlib import Path

import torch

from flagmega.runtime.backends.triton.mr100_adapters.bindings import validate_libraries


def check(directory: Path) -> None:
    validate_libraries(directory, {"decmoe_packed.so"})
    lib = ctypes.CDLL(str(directory.resolve() / "decmoe_packed.so"))
    device = torch.device("cuda:0")
    # Packed Q4_0 nibble 9 and unit scales make every dequantized weight +1.
    groups = 256 * 2048 * (512 // 32)
    bank = torch.full((groups * 18,), 0x99, device=device, dtype=torch.uint8)
    bank[groups * 16:].view(torch.bfloat16).fill_(1)
    x = torch.zeros((2, 8, 512), device=device, dtype=torch.bfloat16)
    # Halfway between consecutive BF16 values, 1 + 2^-8 rounds to 1.
    # Weighting first gives ((1 + 2^-8) - 1) / 2 = 2^-9 exactly.
    x[:, 0, 0] = 1
    x[:, 0, 1] = 2**-8
    x[:, 1, 0] = -1
    weights = torch.tensor([0.5, 0.5] + [0.] * 6, device=device, dtype=torch.float32)
    ids = torch.tensor([list(range(8)), [8, 1, 2, 3, 4, 5, 6, 7]], device=device, dtype=torch.int64)
    stream = torch.cuda.current_stream(device).cuda_stream
    outputs = torch.empty((2, 2048), device=device, dtype=torch.bfloat16)
    for batch in (1, 2):
        for suffix, expected in (("", 0.0), ("_fp32", 2**-9)):
            name = "fm_dec_down_sum" + ("_b2" if batch == 2 else "") + suffix
            fn = getattr(lib, name)
            outputs.fill_(float("nan"))
            tensors = [*x[:batch], bank, *ids[:batch], *([weights] * batch), *outputs[:batch]]
            fn.argtypes = [ctypes.c_int, ctypes.c_int] + [ctypes.c_void_p] * (len(tensors) + 1)
            rc = fn(8, 0, *(tensor.data_ptr() for tensor in tensors), stream)
            if rc:
                raise RuntimeError(f"{name} failed with status {rc}")
            actual = outputs[:batch].float().cpu()
            torch.testing.assert_close(actual, torch.full_like(actual, expected), rtol=0, atol=0)
            print(name, actual.numel(), expected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lib-dir", type=Path, required=True)
    check(parser.parse_args().lib_dir)
