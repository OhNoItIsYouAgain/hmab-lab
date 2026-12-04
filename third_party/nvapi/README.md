# NVAPI (third-party)

Unmodified copy of part of NVIDIA's NVAPI SDK. It is used by `cuda-lab/diag/nvapi_probe.cu` (`make diag STEP=nvapi`), the step 3d-F probe: can CUDA use CPU-visible VRAM allocated through NVAPI's D3D12 extension (`NvAPI_D3D12_CreateHeap2` / `NvAPI_D3D12_CreateCommittedResource` with the CPU-visible VRAM hint)? The NVAPI runtime (`nvapi64.dll`) comes with the NVIDIA driver; the import library below links against it.

- Source: https://github.com/NVIDIA/nvapi, commit `51e5aae4bc40c3ccd3fb7d4dfd94256e7bfc496e` ("R620-Developer SDK", 2026-11-10). The repository has no release tags.
- Files: `nvapi.h`, `nvapi_interface.h`, `nvapi_lite_*.h` (included by `nvapi.h`), `amd64/nvapi64.lib`, `License.txt`. NVIDIA's own `README.md` is replaced by this file; it only describes the SDK and states the MIT license, as `License.txt` does. The rest of the SDK is not vendored: other architectures, samples, docs and driver-settings sources.
- License: MIT. `License.txt` covers the `.lib` files, and every vendored header carries `SPDX-License-Identifier: MIT` ("Copyright (c) 2019-2026 NVIDIA CORPORATION & AFFILIATES"). MIT matches AGENTS.md rule 1.6.

To update: replace the files with the same set from a newer commit and change the commit above.
