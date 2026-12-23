// SPDX-License-Identifier: MIT
// Minimal clean-room subset of the ml2code runtime config macros.
//
// The public AMD FidelityFX-SDK does not ship the FSR 4 `ml2code_runtime`
// headers, which are only needed to compile the clean-room PRE kernels. This
// shim supplies the small surface those kernels actually reference so builds
// work from the public SDK alone.
#pragma once

#ifndef ML2C_ENABLE_GLOBAL_BOUNDS
#define ML2C_ENABLE_GLOBAL_BOUNDS 1
#endif
#ifndef ML2C_ENABLE_SLICE_BOUNDS
#define ML2C_ENABLE_SLICE_BOUNDS 1
#endif
#ifndef ML2C_ENABLE_POISON
#define ML2C_ENABLE_POISON 1
#endif

// The clean-room kernels never rely on unaligned/poisoned tensor accesses.
#define ML2C_POISON_ON_UNALIGNED_READS_H(p)
#define ML2C_POISON_ON_UNALIGNED_WRITES_H(p, v)
#define ML2C_POISON_ON_UNALIGNED_READS_I8(p)
#define ML2C_POISON_ON_UNALIGNED_WRITES_I8(p, v)
