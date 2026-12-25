# Third-party headers

## `optiscaler_plugin.h`

- **Source:** <https://raw.githubusercontent.com/optiscaler/OptiScaler/master/plugin_sdk/optiscaler_plugin.h>
  (upstream commit `d2fd6af9882fe1207a6ebf215c3fc630a380b868`, fetched 2026-12-25).
- **License:** MIT (SPDX-License-Identifier: MIT; Copyright (c) 2026 OptiScaler contributors).
- **API version:** `OPTI_PLUGIN_API_VERSION 3` (adds `RegisterProvider`).
- **Usage here:** vendored verbatim as a plain C header; the provider DLL
  (`optiscaler_plugin.cpp`) and the ASI loader (`asi_loader.cpp`) compile
  against it without linking OptiScaler or ImGui.
- **Exports:** the OptiScaler SDK README and sample plugin export only
  `OptiPluginInit` (no `InitializeASI` is required); this repo follows that.
- **Compatibility:** fields are only appended upstream, so optional fields are
  guarded with `OPTI_API_HAS(api, Field)` (for example `RegisterProvider` and
  `Log`).
