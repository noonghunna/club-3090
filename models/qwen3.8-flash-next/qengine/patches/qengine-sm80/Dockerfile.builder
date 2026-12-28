# Build-only image for QEngine's CUDA libraries: the author's build stage (Dockerfile, "build:
# libqengine.so") without the source, so any QEngine tree can be mounted and built for any arch.
FROM nvidia/cuda:13.1.1-devel-ubuntu24.04
RUN apt-get update && apt-get install -y --no-install-recommends cmake ninja-build g++ \
    && rm -rf /var/lib/apt/lists/*
