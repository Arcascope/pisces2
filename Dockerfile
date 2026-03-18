# syntax=docker/dockerfile:1

# Use NVIDIA TensorFlow container as base
FROM nvcr.io/nvidia/tensorflow:25.02-tf2-py3

# Define build arguments
# `ubuntu` already exists
ARG USERNAME=ubuntu  
ARG USER_ID=1000
ARG GROUP_ID=1000

# Create group if it doesn't exist
RUN if ! getent group ${USERNAME} > /dev/null; then \
    groupadd -g ${GROUP_ID} ${USERNAME}; \
    fi

# Create user if it doesn't exist
RUN if ! getent passwd ${USERNAME} > /dev/null; then \
    useradd -u ${USER_ID} -g ${GROUP_ID} -m -s /bin/bash ${USERNAME}; \
    fi

# Debug: Verify UID
RUN id -u ${USERNAME}
# Debug: Verify User exists
RUN getent passwd ${USERNAME}

# Set ulimits for memlock and stack (equivalent to --ulimit flags)
RUN echo "* soft memlock unlimited" >> /etc/security/limits.conf && \
    echo "* hard memlock unlimited" >> /etc/security/limits.conf && \
    echo "* soft stack 65536" >> /etc/security/limits.conf && \
    echo "* hard stack 65536" >> /etc/security/limits.conf

# Install nvtop for GPU monitoring and git, plus build dependencies
RUN apt-get update && apt-get install -y nvtop git cmake build-essential && rm -rf /var/lib/apt/lists/*

# Build finufft at /tmp/finufft — setup.py hardcodes these paths
RUN mkdir -p /tmp/finufft && cd /tmp/finufft && \
    git clone https://github.com/flatironinstitute/finufft.git . && \
    mkdir -p build && cd build && \
    cmake -DCMAKE_BUILD_TYPE=Release -DFINUFFT_STATIC_LINKING=OFF -DBUILD_TESTING=OFF .. && \
    make -j$(nproc) && \
    cmake --install . --prefix /usr/local && \
    cp -r /tmp/finufft/include/* /usr/local/include/ && \
    ldconfig && \
    echo "=== Checking finufft at paths setup.py requires ===" && \
    ls -la /tmp/finufft/include/finufft.h && \
    ls -la /tmp/finufft/build/src/libfinufft.so && \
    echo "=== Checking FFTW headers cmake fetched ===" && \
    ls -la /tmp/finufft/build/_deps/fftw3-src/api/fftw3.h && \
    ls /tmp/finufft/build/_deps/fftw3-build/ | head -5 && \
    echo "=== System install check ===" && \
    ldconfig -p | grep finufft | head -5 || true

# Set up library paths for finufft
ENV LD_LIBRARY_PATH=/tmp/finufft/build/src:/usr/local/lib
ENV PKG_CONFIG_PATH=/usr/local/lib/pkgconfig

RUN mkdir /app

# Clone sensor_preprocessing_cpp and install senpy locally with finufft available
RUN mkdir -p /opt/sensor_preprocessing_cpp && \
    git clone https://github.com/Arcascope/sensor_preprocessing_cpp.git /opt/sensor_preprocessing_cpp

RUN cd /opt/sensor_preprocessing_cpp/senpy && \
    git checkout nufft-fix && \
    # Verify finufft is available before building
    echo "Checking for finufft..." && \
    test -f /tmp/finufft/include/finufft.h && echo "✓ finufft.h found" || echo "✗ finufft.h NOT found - NUFFT will be disabled!" && \
    test -f /tmp/finufft/build/src/libfinufft.so && echo "✓ libfinufft.so found" || echo "✗ libfinufft.so NOT found - NUFFT will be disabled!" && \
    # Build senpy with verbose output and capture to file
    echo "=== Starting senpy build ===" && \
    pip install -v . 2>&1 | tee /tmp/senpy_build.log && \
    echo "=== Build complete, saving log ===" && \
    cp /tmp/senpy_build.log /app/senpy_build.log || true

# Set working directory
WORKDIR /app

# Copy only the necessary files for package installation
COPY pyproject.toml .
COPY README.md .

# Copy the Python source code
COPY src/ src/

# Copy the warning grep script
COPY warning_grep.sh .

# Install pisces2 (will use the locally-installed senpy)
RUN pip install .
# Switch to non-root user
USER $USERNAME

# Switch to user workspace dir
WORKDIR /home/${USERNAME}/workspace

# Copy run config into workspace
COPY run_config.py .

# Set environment variables for better container behavior
ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility,video

# Set the default command
CMD ["/bin/bash"]

# Add labels with recommended runtime options for documentation
LABEL runtime.options.gpu="--gpus all"
LABEL runtime.options.ipc="--ipc=host"
LABEL runtime.options.security="--security-opt label=disable"
LABEL runtime.example="docker run -it --gpus all --ipc=host --security-opt label=disable -v /path/to/data:/home/pisces/workspace pisces2:latest"
