# Installing the UniVTAC simulator

[← TacForcing](../README.md) · [Run an evaluation](../README.md#-evaluation-on-univtac)

These instructions reproduce the Linux setup used for evaluation on an RTX 4090. They install the simulator in `../tacforcing-sim` and create a Python 3.10 Conda environment named `UniVTAC`. Training only requires the [model environment](../README.md#training-and-inference-environment).

> [!IMPORTANT]
> Use a fresh directory and a dedicated Isaac Sim installation. The last step moves conflicting Python packages into a backup directory. Keep any shared Isaac Sim installation separate.

## 1. Prepare the build environment

Start in the TacForcing repository root and use the same shell for all four steps. Install Conda, Git, curl, unzip, zip, Ninja, pkg-config, FFmpeg and the NVIDIA Vulkan driver. The native extensions use CMake 3.26, GCC and G++ 11.4, and the CUDA 12.4 toolkit with `nvcc` on your `PATH` and `cuda_profiler_api.h` available.

The commands verify the [Isaac Sim 4.5.0 archive](https://download.isaacsim.omniverse.nvidia.com/isaac-sim-standalone-4.5.0-linux-x86_64.zip) and pin Isaac Lab 2.1.1, cuRobo 0.7.8 and [UniVTAC with its bundled TacEx](https://github.com/univtac/UniVTAC/blob/08903f268d4122fae00621ba3ab0433a9e10d726/docs/Installation.md).

```bash
export TACFORCING_ROOT="$PWD"
export SIM_ROOT="$PWD/../tacforcing-sim"
mkdir -p "$SIM_ROOT"
cd "$SIM_ROOT"
export UNIVTAC_ROOT="$SIM_ROOT/UniVTAC"
git clone https://github.com/univtac/UniVTAC.git
git -C UniVTAC checkout 08903f268d4122fae00621ba3ab0433a9e10d726
git clone --depth 1 --branch v2.1.1 https://github.com/isaac-sim/IsaacLab.git
git clone --depth 1 --branch v0.7.8 https://github.com/NVlabs/curobo.git
curl -fL https://download.isaacsim.omniverse.nvidia.com/isaac-sim-standalone-4.5.0-linux-x86_64.zip -o isaacsim.zip
echo "c33a452a39bccd2a8a7917b06b5812c6a9d08352e0f03ee42b59d4fdc81b7fb9  isaacsim.zip" | sha256sum -c -
unzip -q isaacsim.zip -d isaacsim
ln -s ../isaacsim IsaacLab/_isaac_sim
conda create -n UniVTAC python=3.10 -y
conda activate UniVTAC
export PYTHONNOUSERSITE=1
export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
export CMAKE_CUDA_ARCHITECTURES=89 TORCH_CUDA_ARCH_LIST=8.9
export CPATH="$CUDA_HOME/targets/x86_64-linux/include${CPATH:+:$CPATH}"
export LIBRARY_PATH="$CUDA_HOME/targets/x86_64-linux/lib:$CUDA_HOME/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export MAX_JOBS=8
```

## 2. Install PyTorch, Isaac Lab and TacEx

Install PyTorch 2.5.1 and the matching `torch_scatter` wheel before loading Isaac Sim. The bundled TacEx installer selects a wheel for PyTorch 2.8, so the commands below install the dependencies explicitly.

```bash
python -m pip install setuptools==75.8.2 wheel==0.45.1 setuptools_scm==8.3.1 \
  pybind11==2.13.6 mypy==1.15.0 numpy==1.26.4 toml
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install 'https://data.pyg.org/whl/torch-2.5.0%2Bcu121/torch_scatter-2.1.2%2Bpt25cu121-cp310-cp310-linux_x86_64.whl'
python -m pip install --no-build-isolation numpy==1.26.4 scipy==1.15.3 \
  pin==2.7.0 eigenpy==3.5.1 cmeel-boost==1.83.0 cmeel-urdfdom==3.1.1.1 \
  pin-pink==3.1.0 dex-retargeting==0.4.6 numba==0.61.2 scikit-learn==1.7.2 tensorboard==2.20.0 \
  warp-lang==1.7.2 transformers==4.51.3 trimesh==4.7.4 opencv-python-headless==4.11.0.86 \
  h5py==3.14.0 transforms3d==0.4.2 PyYAML decorator tqdm pillow==11.2.1 \
  numpy-quaternion==2024.0.8 yourdfpy==0.0.58 scikit-image==0.25.2 importlib_resources \
  pytorch-kinematics==0.10.0 wildmeshing==0.4.1 imageio==2.37.0 imageio-ffmpeg==0.6.0 \
  matplotlib==3.10.7 debugpy psutil nvidia-ml-py pre-commit click==8.3.3 websockets==16.0 tomli==2.4.1 \
  -e IsaacLab/source/isaaclab -e IsaacLab/source/isaaclab_assets -e IsaacLab/source/isaaclab_tasks
export TACEX="$UNIVTAC_ROOT/third_party/TacEx/source"
python -m pip install --no-deps --no-build-isolation -e "$TACEX/tacex" \
  -e "$TACEX/tacex_assets" -e "$TACEX/tacex_tasks" -e curobo
```

## 3. Build PyUIPC

Build PyUIPC 0.9.0 from the bundled source. The commands use the vcpkg baseline and the fmt and spdlog revisions specified by libuipc. The tinygltf 2.9.3 archive changed after that baseline, so the overlay pins the replacement archive digest.

```bash
git clone https://github.com/microsoft/vcpkg.git
git -C vcpkg checkout b2cb0da531c2f1f740045bfe7c4dac59f0b2b69c
./vcpkg/bootstrap-vcpkg.sh -disableMetrics
export VCPKG_FORCE_SYSTEM_BINARIES=1
export VCPKG_ROOT="$SIM_ROOT/vcpkg"
export CMAKE_TOOLCHAIN_FILE="$VCPKG_ROOT/scripts/buildsystems/vcpkg.cmake"
mkdir -p ports/fmt ports/spdlog
git -C vcpkg archive 405156a2b01c91258bf66768ceb3ae75c1caba7f | tar xf - -C ports/fmt
git -C vcpkg archive 41cf31aa350a44644863d7777489501d240f248c | tar xf - -C ports/spdlog
cp -r vcpkg/ports/tinygltf ports/
sed -i 's/SHA512 [a-f0-9]\{128\}/SHA512 6dbcff3ea602d0aa45ddd87a87d32ab5ab5453901891dbccfbc660746fe11c5bd814d6f74707244351dd6326e17f6d9ad7c384417db126122cc4a2cba20b205c/' ports/tinygltf/portfile.cmake
./vcpkg/vcpkg install --overlay-ports="$SIM_ROOT/ports" eigen3 catch2 libigl spdlog fmt \
  cppitertools dylib nlohmann-json magic-enum tinygltf tbb urdfdom cpptrace
export UIPC="$TACEX/tacex_uipc"
mkdir -p "$UIPC/build"
ln -s "$VCPKG_ROOT/installed" "$UIPC/build/vcpkg_installed"
cmake -S "$UIPC/libuipc" -B "$UIPC/build" -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="$CMAKE_TOOLCHAIN_FILE" -DVCPKG_MANIFEST_MODE=OFF \
  -DUIPC_PYTHON_EXECUTABLE_PATH="$(command -v python)" -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DUIPC_BUILD_PYBIND=ON -DUIPC_DEV_MODE=ON -DUIPC_BUILD_GUI=OFF \
  -DUIPC_BUILD_EXAMPLES=OFF -DUIPC_BUILD_TESTS=OFF -DUIPC_BUILD_BENCHMARKS=OFF \
  -DCMAKE_BUILD_TYPE=Release
cmake --build "$UIPC/build" --parallel 8
site="$CONDA_PREFIX/lib/python3.10/site-packages"
printf '%s\n' "$UIPC" > "$site/tacex_uipc.pth"
python -m pip check
cd "$TACFORCING_ROOT"
```

## 4. Resolve Isaac Sim package conflicts

At startup, Isaac Sim adds its CUDA 11.8 build of PyTorch to the import path. This can cause the first tactile frame to fail even when PyTorch imports successfully in the shell.

Run this block **once in the new, dedicated installation**. It moves the conflicting packages to `$SIM_ROOT/original-isaac-packages` and keeps the bundled NumPy and OpenCV builds.

```bash
python - <<'PYTHON'
import os
from pathlib import Path

root = Path(os.environ["SIM_ROOT"]).resolve()
sim = root / "isaacsim"
backup = root / "original-isaac-packages"
names = set("torch torchgen torchvision torchaudio torio functorch sympy isympy.py gymnasium filelock scipy imageio packaging click starlette h11 websockets PIL pillow typing_extensions.py typing_extensions".split())
for bundle in sim.glob("ext*/**/pip_prebundle"):
    if not bundle.parent.name.startswith(("omni.isaac.ml_archive", "omni.isaac.core_archive", "omni.pip.cloud", "omni.pip.compute", "omni.kit.pip_archive-")):
        continue
    for package in list(bundle.iterdir()):
        name = package.name.split("-", 1)[0].removesuffix(".libs")
        if name in names:
            target = backup / package.relative_to(sim)
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                raise FileExistsError(target)
            package.rename(target)
PYTHON
```

## Verify the installation

After installing the [Python 3.11 model environment](../README.md#training-and-inference-environment), open a fresh shell and [activate the simulator](../README.md#environment-activation). Run this check once after installation.

```bash
python - <<'PYTHON'
import torch, torchvision, torch_scatter, uipc, curobo, cv2
from isaaclab.app import AppLauncher
print(torch.__version__, torchvision.__version__, torch_scatter.__version__)
PYTHON
```

The expected versions are `2.5.1+cu121 0.20.1+cu121 2.1.2+pt25cu121`.

If the check or evaluation reports a missing `libuipc_*.so` library, add the UIPC library directory to the current shell and retry.

```bash
UIPC_BIN="$CONDA_PREFIX/lib/python3.10/site-packages/uipc/modules/Release/bin"
export LD_LIBRARY_PATH="$UIPC_BIN${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```
