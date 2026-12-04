# Vulkan headers (third-party)

Unmodified copy of the Khronos Vulkan headers, used by `cuda-lab/diag/rebar.cu` (`make diag STEP=rebar`: CPU access to CPU-visible VRAM, the Resizable BAR window, allocated with Vulkan) and by the unfinished variant `rebar` on branch `wip/rebar-variant`. Only the headers are vendored; the programs load the Vulkan loader (`vulkan-1.dll` / `libvulkan.so.1`) at run time, so no Vulkan SDK is needed to build or run.

- Source: https://github.com/KhronosGroup/Vulkan-Headers, tag `v1.4.341` (`VK_HEADER_VERSION 341`, the loader version on the PC when this was added).
- Files: `include/vulkan/{vulkan.h, vulkan_core.h, vk_platform.h, vulkan_win32.h}` and `include/vk_video/*.h` (included by `vulkan_core.h`).
- License: the header files carry `SPDX-License-Identifier: Apache-2.0`; texts in `LICENSE.md` and `LICENSES/`. Apache-2.0 is MIT-compatible (AGENTS.md rule 1.6).

To update: replace the files with the same set from a newer tag and change the tag above.

Optional for development: the LunarG Vulkan SDK (https://vulkan.lunarg.com/sdk/home) provides the validation layer `VK_LAYER_KHRONOS_validation`; with it installed, `HMAB_VK_VALIDATION=1` turns it on in both programs (messages go to stderr).
