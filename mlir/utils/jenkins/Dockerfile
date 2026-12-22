# ROCm 10.x is no longer published to repo.radeon.com/rocm/apt; the multi-arch
# TheRock build ships as the rocm/dev-ubuntu-24.04:<version>-full image, which
# already contains the full SDK (HIP, LLVM, rocBLAS, hipBLASLt, MIOpen, ...).
ARG ROCM_VERSION=10.2.0
FROM rocm/dev-ubuntu-24.04:${ROCM_VERSION}-full
LABEL maintainer="ROCm Dev Support <rocm-dev.support@amd.com>"

ARG ROCM_VERSION
ARG ROCM_PATH=/opt/rocm

USER root

ENV DEBIAN_FRONTEND noninteractive
# Ubuntu 24.04 ships pip with PEP 668 enabled, which blocks system-wide
# installs. Our CI image intentionally installs Python deps into the system
# interpreter, so opt out of the externally-managed-environment guard.
ENV PIP_BREAK_SYSTEM_PACKAGES=1

RUN apt-get clean all

# --------------------- Section 1: ported from llvm-premerge-checks -----------------
# Keep this section up-to-date with the upstream
# https://github.com/google/llvm-premerge-checks/blob/main/containers/buildbot-linux/Dockerfile
RUN echo 'install build dependencies'; \
    apt-get update ;\
    apt-get install -y --no-install-recommends \
        locales openssh-client gnupg ca-certificates apt-transport-https \
        zip wget curl git \
        gdb build-essential  \
        ninja-build \
        libelf-dev libffi-dev gcc-multilib libmpfr-dev libpfm4-dev \
        python3 python3-psutil python3-pip python3-setuptools \
        lsb-release software-properties-common \
        swig python3-dev libedit-dev libncurses5-dev libxml2-dev libxslt-dev liblzma-dev golang rsync jq \
        # for libc++ tests that use the timezone database of the chrono header
        tzdata \
        # for llvm installation script
        sudo \
        # build scripts
        nodejs ccache \
        # shell users
        less vim

# Install cmake 3.23+ from source.
RUN wget --no-verbose -O /cmake.sh https://github.com/Kitware/CMake/releases/download/v3.23.3/cmake-3.23.3-linux-x86_64.sh; \
    chmod +x /cmake.sh; \
    mkdir -p /etc/cmake; \
    /cmake.sh --prefix=/etc/cmake --skip-license; \
    ln -s /etc/cmake/bin/cmake /usr/bin/cmake; \
    ln -s /etc/cmake/bin/ctest /usr/bin/ctest; \
    cmake --version; \
    rm /cmake.sh

# LLVM must be installed after prerequisite packages.
ENV LLVM_VERSION=20
RUN echo 'install llvm ${LLVM_VERSION}' && \
    wget --no-verbose https://apt.llvm.org/llvm.sh && \
    chmod +x llvm.sh && \
    ./llvm.sh ${LLVM_VERSION} && \
    apt-get update && \
    apt-get install -y --no-install-recommends clang-${LLVM_VERSION} clang-format-${LLVM_VERSION} clang-tidy-${LLVM_VERSION} lld-${LLVM_VERSION} && \
    ln -s /usr/bin/clang-${LLVM_VERSION} /usr/bin/clang && \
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
    ln -s /usr/bin/llvm-cxxfilt-${LLVM_VERSION} /usr/bin/llvm-cxxfilt && \
    clang --version

RUN echo 'configure locale' && \
    sed --in-place '/en_US.UTF-8/s/^#//' /etc/locale.gen && \
    locale-gen
ENV LANG en_US.UTF-8
ENV LANGUAGE en_US:en
ENV LC_ALL en_US.UTF-8

# Python dependencies for static-checks/premerge-checks.py.
COPY static-checks/requirements.txt llvm-requirements.txt

ADD "https://raw.githubusercontent.com/ROCm/rocMLIR/develop/pip_requirements.txt" requirements.txt

# --------------------- Section 2: Rock dialect setups -----------------
RUN apt-get update && apt-get install -y --no-install-recommends \
  apt-utils \
  gpg \
  libnuma-dev

RUN apt-get update && apt-get install -y --no-install-recommends \
           python3-venv \
    && apt upgrade -y \
    && python3 -m pip install --upgrade --ignore-installed pip \
    && pip3 install -r llvm-requirements.txt \
    && pip3 install -r requirements.txt
    # ^ pip install pandas... is needed to output performance tests and regenerate test suites
    # Has a copy of the requirements.txt install bit for the new python version

# hip-python provides the `hip` module that perfRunner.py / tuningRunner.py
# import to query devices and run tuning on the GPU.
RUN pip3 install --index-url https://test.pypi.org/simple/ hip-python

# Need "render" group because some CI hosts have /dev/kfd under it.
RUN groupadd -f render

# ROCm itself comes from the base image; only install the remaining host tools.
RUN apt-get update && \
  apt-get install -y --no-install-recommends \
  libelf1 \
  pkg-config \
  kmod \
  file \
  netcat-openbsd \
  libdrm-dev \
  libsqlite3-dev \
  parallel && \
  apt-get clean && \
  rm -rf /var/lib/apt/lists/*

# TheRock installs the compiler under ${ROCM_PATH}/lib/llvm; the CI scripts
# still reference the classic ${ROCM_PATH}/llvm location.
RUN if [ ! -e ${ROCM_PATH}/llvm ]; then ln -s lib/llvm ${ROCM_PATH}/llvm; fi && \
    ${ROCM_PATH}/llvm/bin/clang++ --version && \
    ${ROCM_PATH}/bin/hipconfig --version && \
    grep -q hipLaunchAttributeClusterDimension ${ROCM_PATH}/include/hip/hip_runtime_api.h

# TheRock does not register its libraries with the dynamic linker; hip-python
# dlopens libamdhip64.so by bare name.
RUN echo "${ROCM_PATH}/lib" > /etc/ld.so.conf.d/rocm.conf && ldconfig && \
    ldconfig -p | grep -q libamdhip64.so

RUN id -u ubuntu >/dev/null 2>&1 || useradd -m -u 1000 -s /bin/bash ubuntu

# Default to the base image's unprivileged "ubuntu" user (uid 1000). Jenkins
# replaces it with the agent's uid via `docker run -u`, and images built FROM
# this one have to switch to `USER root` for their own install steps.
USER ubuntu
