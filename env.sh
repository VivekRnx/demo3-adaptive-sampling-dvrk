#!/usr/bin/env bash

export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/nvidia_icd.json
export VK_ICD_FILENAMES=$VK_DRIVER_FILES
export __NV_PRIME_RENDERER_OFFLOAD=1
export __GLX_VENDOR_LIBRARY_NAME=nvidia
export CUDA_VISIBLE_DEVICES=0

conda activate demo3
cd "$(dirname "${BASH_SOURCE[0]}")"

echo "DEMO3 env active - $(vulkaninfo --summary 2>/dev/null | grep deviceName | head -1)"

