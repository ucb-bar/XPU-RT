# QAIRT host tools (qairt-converter, qairt-quantizer, qnn-context-binary-generator) for board/qd.sh.
# The SDK is not in the image: qd.sh mounts $QAIRT_SDK at /qnn.  Build: $DOCKER build -t $QNN_IMAGE board/
FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive

# Python 3.10 and the LLVM runtime the QAIRT 2.45 x86_64 tools link against
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 \
    python3.10-dev \
    python3-pip \
    libc++-dev \
    libc++abi-dev \
    libatomic1 \
    libllvm14 \
    curl \
    unzip \
    && rm -rf /var/lib/apt/lists/*

# converter dependencies; the qairt-converter of 2.45 fails with newer onnx (no onnx.version)
RUN python3.10 -m pip install --no-cache-dir \
    'numpy<2' \
    'onnx==1.17.0' \
    'onnxruntime==1.19.2' \
    onnx-simplifier \
    pyyaml \
    pandas \
    packaging \
    decorator \
    attrs \
    scipy \
    psutil \
    pytest \
    tflite

ENV QNN_SDK_ROOT=/qnn
ENV PYTHONPATH=/qnn/lib/python:${PYTHONPATH}
ENV PATH=/qnn/bin/x86_64-linux-clang:${PATH}
ENV LD_LIBRARY_PATH=/qnn/lib/x86_64-linux-clang:${LD_LIBRARY_PATH}

WORKDIR /workspace
