FROM ubuntu:26.04
LABEL maintainer="ROCm Dev Support <rocm-dev.support@amd.com>"

ARG ROCM_VERSION=10.2
ARG LLVM_VERSION=20

ENV DEBIAN_FRONTEND=noninteractive
ENV ROCM_PATH=/opt/rocm/core-${ROCM_VERSION}
ENV PATH="${ROCM_PATH}/bin:$PATH"

RUN apt update && \
  apt upgrade -y && \
  apt install -y --no-install-recommends ca-certificates sudo curl gpg && \
  curl https://stable.repo.amd.com/rocm/gpg/packages.gpg \
    | gpg --dearmor > /etc/apt/keyrings/amdrocm.gpg

COPY <<EOF /etc/apt/sources.list.d/amdrocm-stable.sources
X-Repo-Id: amdrocm-stable
Types: deb
URIs: https://stable.repo.amd.com/rocm/core/packages/ubuntu2604/
Suites: stable
Components: main
Architectures: amd64
Signed-By: /etc/apt/keyrings/amdrocm.gpg
Enabled: yes
EOF

# Install build/test dependencies
COPY pip_requirements.txt .
RUN apt update && \
  apt install -y --no-install-recommends \
    git cmake ninja-build \
    amdrocm-runtime-dev${ROCM_VERSION} amdrocm-amdsmi${ROCM_VERSION} \
    clang-${LLVM_VERSION} clang-format-${LLVM_VERSION} clang-tidy-${LLVM_VERSION} lld-${LLVM_VERSION} \
    python3-dev python3-pip \
    # psutil required to set timeout while running lit tests
    python3-psutil \
    # zstd required to build rocmlir-tuning-driver
    libzstd-dev && \
  echo "${ROCM_PATH}/lib" > /etc/ld.so.conf.d/rocm.conf && ldconfig && \
  python3 -m pip install --break-system-packages -r pip_requirements.txt && \
  rm pip_requirements.txt

# Link clang/llvm binaries
RUN ln -s /usr/bin/clang-${LLVM_VERSION} /usr/bin/clang && \
  ln -s /usr/bin/clang++-${LLVM_VERSION} /usr/bin/clang++ && \
  ln -s /usr/bin/clang-tidy-${LLVM_VERSION} /usr/bin/clang-tidy && \
  ln -s /usr/bin/clang-tidy-diff-${LLVM_VERSION}.py /usr/bin/clang-tidy-diff && \
  ln -s /usr/bin/clang-format-${LLVM_VERSION} /usr/bin/clang-format && \
  ln -s /usr/bin/git-clang-format-${LLVM_VERSION} /usr/bin/git-clang-format && \
  ln -s /usr/bin/clang-format-diff-${LLVM_VERSION} /usr/bin/clang-format-diff && \
  ln -s /usr/bin/lld-${LLVM_VERSION} /usr/bin/lld && \
  ln -s /usr/bin/lldb-${LLVM_VERSION} /usr/bin/lldb && \
  ln -s /usr/bin/ld.lld-${LLVM_VERSION} /usr/bin/ld.lld && \
  ln -s /usr/bin/llvm-profdata-${LLVM_VERSION} /usr/bin/llvm-profdata && \
  ln -s /usr/bin/llvm-cov-${LLVM_VERSION} /usr/bin/llvm-cov && \
  ln -s /usr/bin/llvm-symbolizer-${LLVM_VERSION} /usr/bin/llvm-symbolizer && \
  ln -s /usr/bin/llvm-cxxfilt-${LLVM_VERSION} /usr/bin/llvm-cxxfilt

# Install dependencies of premerge-checks.py
COPY mlir/utils/jenkins/static-checks/requirements.txt .
RUN python3 -m pip install --break-system-packages -r requirements.txt && \
  rm requirements.txt

COPY --chmod=0440 <<EOF /etc/sudoers.d/ubuntu
ubuntu ALL=(ALL) NOPASSWD:ALL
EOF

USER ubuntu
