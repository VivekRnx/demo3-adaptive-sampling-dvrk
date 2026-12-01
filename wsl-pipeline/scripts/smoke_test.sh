#!/usr/bin/env bash
# Quick sanity check of both envs: imports, CUDA on the RTX 50xx, simulator rendering.
source "$(dirname "$0")/common.sh"
echo "== vulkan devices"; vulkaninfo --summary 2>/dev/null | grep -E "deviceName|driverName" || echo "vulkaninfo failed"
for e in demo3 demo3-robosuite; do
  echo "== $e"
  "$ENV_DIR/$e/bin/python" - <<'PY'
import torch, numpy, mujoco
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
x = torch.randn(1024, 1024, device="cuda"); print("matmul ok", float((x @ x).sum()) != 0)
print("numpy", numpy.__version__, "mujoco", mujoco.__version__)
for m in ("metaworld", "mani_skill", "sapien", "robosuite", "tensordict", "torchrl"):
    try:
        mod = __import__(m); print(m, getattr(mod, "__version__", "ok"))
    except Exception as ex:
        print(m, "-", type(ex).__name__, str(ex)[:80])
PY
done
