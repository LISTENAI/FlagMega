/* Copyright 2025- FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

// FTT -- FlagMega Tensor Template.
//
// Dimension, shape and vector infrastructure for FTT (see THIRD-PARTY-LICENSE).
// Tensor views use caller-owned storage from the generated buffer plan.
//
// Arch dispatch uses one macro to select the arch directory,
// and only `arch/<name>/*` changes per target.  Iluvatar BI-V150 is the first
// arch; adding another means adding a sibling directory with `arch_types.h`
// and `primitive_ops.h`, not touching the layers above.

#include "compiler_defs.h"
#include "shape.h"
#include "tensor.h"
#include "vector_ops.h"
#include "utility.h"
#include "apply.h"

#if defined(FTT_ARCH_ILUVATAR)
#include "arch/iluvatar/arch_types.h"
#include "arch/iluvatar/primitive_ops.h"
#elif defined(FTT_ARCH_NVIDIA)
#include "arch/nvidia/arch_types.h"
#include "arch/nvidia/primitive_ops.h"
#elif defined(FTT_ARCH_AMD)
#include "arch/amd/arch_types.h"
#include "arch/amd/primitive_ops.h"
#include "arch/amd/host_api.h"
#elif defined(FTT_ARCH_ESPRESSIF_ESP32P4)
#include "arch/espressif/arch_types.h"
#include "arch/espressif/primitive_ops.h"
#elif defined(FTT_ARCH_CPU)
#include "arch/cpu/arch_types.h"
#include "arch/cpu/primitive_ops.h"
#elif defined(FTT_ARCH_HEXAGON)
#include "arch/hexagon/arch_types.h"
#include "arch/hexagon/primitive_ops.h"
#elif defined(FTT_ARCH_SPACEMIT_K3)
#include "arch/spacemit/arch_types.h"
#include "arch/spacemit/primitive_ops.h"
#endif

#if defined(FTT_ARCH_ILUVATAR) || defined(FTT_ARCH_NVIDIA) || defined(FTT_ARCH_ESPRESSIF_ESP32P4) || defined(FTT_ARCH_HEXAGON) || defined(FTT_ARCH_SPACEMIT_K3) || defined(FTT_ARCH_AMD)
#include "primitive_ops.h"
#endif
#if defined(FTT_ARCH_CPU)
#include "primitive_ops.h"
#include "arch/cpu/packed_dot.h"
#include "arch/cpu/packed_int8_dot.h"
#endif
