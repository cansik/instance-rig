FROM python:3.13-slim-bookworm

# Open3D, OpenCV and headless Vulkan rendering with Mesa on CPU Spaces.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libegl1 libgl1 libglib2.0-0 libgomp1 libsm6 libusb-1.0-0 libxext6 libxrender1 \
    libvulkan1 mesa-vulkan-drivers \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -m -u 1000 user \
    && install -d -o user -g user /home/user/app
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /usr/local/bin/uv

USER user
ENV HOME=/home/user \
    PATH=/home/user/app/.venv/bin:$PATH \
    XDG_RUNTIME_DIR=/home/user/run \
    MAX_UPLOAD_MIB=25 \
    OMP_NUM_THREADS=2
WORKDIR /home/user/app
COPY --chown=user pyproject.toml uv.lock ./
RUN mkdir -m 700 "$XDG_RUNTIME_DIR" \
    && uv sync --frozen --no-dev --group demo --no-install-project --no-cache \
    && python -c "from pathlib import Path; from visiongraph_bodypix import BodyPixPoseConfig; BodyPixPoseConfig.RESNET_S16_480x640.value.download(Path.home() / '.cache' / 'instancerig')"

COPY --chown=user instancerig/ instancerig/
COPY --chown=user demo/ demo/
RUN python -c "import demo.app"
CMD ["python", "-m", "uvicorn", "demo.app:app", "--host", "0.0.0.0", "--port", "7860"]
