// SPDX-License-Identifier: MIT
// Include shim: the clean-room FSR 4 resource/binding header lives in
// provider/shaders/reimpl411/. RCAS (and other SDK-style shaders) include it
// as "fsr4/ffx_fsr4_upscale_resources.h", which the public SDK does not ship.
#pragma once
#include "../../reimpl411/ffx_fsr4_upscale_resources.h"
