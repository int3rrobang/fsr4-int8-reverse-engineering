// SPDX-License-Identifier: MIT
// Multi-slot weight table introspection (OptiScaler "Weights" dropdown).
//
// A test build can bake several expanded t18 weight tables into the DLL
// (build_412_lite_dll.py --weight-slot NAME=PATH ...). Slot 0 is the default
// (kT18); the host swaps the bound t18 SRV to the selected slot on the next
// frame. Implemented in ffx_api_impl.cpp from the generated t18_slots.inc.
#pragma once

#ifdef __cplusplus
extern "C" {
#endif

int fsr411_weight_slot_count(void);
const char* fsr411_weight_slot_name(int slot);

#ifdef __cplusplus
}
#endif
