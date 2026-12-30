# DeepTuner's env in a container, for tier 1's kick-tires, quick and quick-infer modes (ae/env/README.md).
#   docker build -f ae/env/Dockerfile -t deeptuner-ae .
#   docker run --rm --gpus all -v DATA:/data:ro -v OUT:/out deeptuner-ae ae/tier1/run.sh waco-spmm quick
FROM ubuntu:22.04

RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl git make rsync zstd \
    && rm -rf /var/lib/apt/lists/*

RUN curl -fsSL -o /tmp/miniforge.sh \
        https://github.com/conda-forge/miniforge/releases/download/24.3.0-0/Miniforge3-24.3.0-0-Linux-x86_64.sh \
    && bash /tmp/miniforge.sh -b -p /opt/conda \
    && rm /tmp/miniforge.sh

ENV CONDA_EXE=/opt/conda/bin/conda TORCH_CUDA_ARCH_LIST="7.0;7.5;8.0;8.6+PTX"

COPY . /opt/deeptuner
WORKDIR /opt/deeptuner
RUN bash ae/env/setup.sh /opt/env \
    && /opt/conda/bin/conda clean -a -y \
    && rm -rf /opt/env/src /root/.cache \
    && grep -m1 '^flags' /proc/cpuinfo | sha256sum > /opt/env/built-for-cpu

ENV PATH=/opt/env/deeptuner/bin:/opt/conda/bin:$PATH PYTHONNOUSERSITE=1 AE_DATA=/data AE_OUT=/out
ENTRYPOINT ["bash", "/opt/deeptuner/ae/env/docker_entry.sh"]
CMD ["ae/env/check.sh", "/opt/env"]
