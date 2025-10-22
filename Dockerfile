# Use NVIDIA TensorFlow container as base
FROM nvcr.io/nvidia/tensorflow:25.02-tf2-py3

# Define build argument for username with default value
ARG USERNAME=pisces2
ARG GROUP=pisces
ARG USER_UID=1234
ARG USER_GID=1001


# Set ulimits for memlock and stack (equivalent to --ulimit flags)
# Note: These will be defaults but can still be overridden at runtime
RUN echo "* soft memlock unlimited" >> /etc/security/limits.conf && \
    echo "* hard memlock unlimited" >> /etc/security/limits.conf && \
    echo "* soft stack 65536" >> /etc/security/limits.conf && \
    echo "* hard stack 65536" >> /etc/security/limits.conf

# Install nvtop for GPU monitoring
RUN apt-get update && apt-get install -y nvtop && rm -rf /var/lib/apt/lists/*

# Create a group with GID 1001 (matching host's pisces group)
RUN groupadd -g ${USER_GID} ${GROUP}

# Create user pisces2 with UID 1234 and add to the pisces group
RUN useradd -u ${USER_UID} -g ${GROUP} -m -s /bin/bash ${USERNAME}

# Set working directory
WORKDIR /app

# Copy only the necessary files for package installation
COPY pyproject.toml .
COPY README.md .

# Copy the Python source code
COPY src/ src/

# Copy the warning grep script
COPY warning_grep.sh .

# Install the package in development mode
RUN pip install .

# Change ownership of the app directory to the non-root user
RUN chown -R $USERNAME:$GROUP /app
RUN chown -R $USERNAME:$GROUP /home/$USERNAME

# Switch to non-root user
USER $USERNAME

# Set environment variables for better container behavior
ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility,video

# Set the default command
CMD ["/bin/bash"]

# Add labels with recommended runtime options for documentation
LABEL runtime.options.gpu="--gpus all"
LABEL runtime.options.ipc="--ipc=host"
LABEL runtime.options.security="--security-opt label=disable"
LABEL runtime.example="docker run -it --gpus all --ipc=host --security-opt label=disable -v /path/to/data:/workspace pisces2"
