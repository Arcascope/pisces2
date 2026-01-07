# syntax=docker/dockerfile:1

# Use NVIDIA TensorFlow container as base
FROM nvcr.io/nvidia/tensorflow:25.02-tf2-py3

# Define build arguments
# `ubuntu` already exists
ARG USERNAME=ubuntu  
ARG USER_UID=1000
ARG GROUP_ID=1000

# Create a group with the right GROUP_ID if it doesn't already exist.
RUN bash set -e if [ "$GROUP_ID" -ne 1000 ]; then groupadd -g ${GROUP_ID} ${USERNAME}; fi

# Create the user with the correct USER_ID if it doesn't exist (UID 1000 exists on this image)
RUN bash set -e if getent passwd ${USERNAME} > /dev/null; then \
    echo "User ${USERNAME} already exists, skipping creation."; \
    else \
    if [ "$USER_UID" -ne 1000 ]; then useradd -u ${USER_UID} -g ${GROUP_ID} -m -s /bin/bash ${USERNAME}; fi \
    fi

RUN id -u ${USERNAME} # Debug: Verify UID
RUN getent passwd ${USERNAME} # Debug: Verify User exists

# Set ulimits for memlock and stack (equivalent to --ulimit flags)
RUN echo "* soft memlock unlimited" >> /etc/security/limits.conf && \
    echo "* hard memlock unlimited" >> /etc/security/limits.conf && \
    echo "* soft stack 65536" >> /etc/security/limits.conf && \
    echo "* hard stack 65536" >> /etc/security/limits.conf

# Install nvtop for GPU monitoring and git
RUN apt-get update && apt-get install -y nvtop git && rm -rf /var/lib/apt/lists/*


# Set working directory
WORKDIR /app

# Copy only the necessary files for package installation
COPY pyproject.toml .
COPY README.md .

# Copy the Python source code
COPY src/ src/

# Copy the warning grep script
COPY warning_grep.sh .

# Configure git to use the token for GitHub authentication using secrets
RUN --mount=type=secret,id=github_token \
    GITHUB_TOKEN=$(cat /run/secrets/github_token) && \
    git config --global url."https://oauth2:${GITHUB_TOKEN}@github.com/".insteadOf "ssh://git@github.com/" && \
    pip install . && \
    git config --global --unset url."https://oauth2:${GITHUB_TOKEN}@github.com/".insteadOf || true

# Switch to non-root user
USER $USERNAME

# Switch to user workspace dir
WORKDIR /home/${USERNAME}/workspace

# Copy run config into workspace
COPY run_config.py .
COPY .vscode /home/${USERNAME}/workspace/.vscode/

# Set environment variables for better container behavior
ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility,video

# Set the default command
CMD ["/bin/bash"]

# Add labels with recommended runtime options for documentation
LABEL runtime.options.gpu="--gpus all"
LABEL runtime.options.ipc="--ipc=host"
LABEL runtime.options.security="--security-opt label=disable"
LABEL runtime.example="docker run -it --gpus all --ipc=host --security-opt label=disable -v /path/to/data:/home/psices/workspace pisces2"
