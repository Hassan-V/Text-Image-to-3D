FROM nvidia/cuda:11.7.1-cudnn8-devel-ubuntu20.04

LABEL name="SD-Wonder3D-Pipeline-API" \
      maintainer="Hassan-V <happyphony71@gmail.com>" \
      lastupdate="2025-08-03"

WORKDIR /workspace

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && \
    apt-get install -y tzdata git wget vim libgl1-mesa-glx libglib2.0-0 unzip && \
    ln -fs /usr/share/zoneinfo/Asia/Shanghai /etc/localtime && \
    dpkg-reconfigure --frontend noninteractive tzdata

# Install Miniconda
RUN wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh && \
    chmod +x Miniconda3-latest-Linux-x86_64.sh && \
    ./Miniconda3-latest-Linux-x86_64.sh -b -p /workspace/miniconda3 && \
    rm Miniconda3-latest-Linux-x86_64.sh

ENV PATH="/workspace/miniconda3/bin:${PATH}"

# Use bash with login to ensure conda works in RUN commands
SHELL ["bash", "--login", "-c"]

# Clone private repo using build arg for token
ARG GITHUB_TOKEN
RUN git clone https://x:${GITHUB_TOKEN}@github.com/Hassan-V/Text-Image-to-3D.git Wonder3D

WORKDIR /workspace/Wonder3D

# Configure conda and accept TOS
RUN conda config --set always_yes yes && \
    conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main && \
    conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r && \
    conda create -n wonder3d python=3.8 && \
    echo "conda activate wonder3d" >> ~/.bashrc

# Use bash login shell for next commands
SHELL ["bash", "--login", "-c"]

# Install requirements
RUN source activate wonder3d && pip install --no-cache-dir -r requirements.txt



# Set default env for next steps
ENV PATH="/workspace/miniconda3/envs/wonder3d/bin:${PATH}"

WORKDIR /workspace/Wonder3D

# Create directories for model weights
RUN mkdir -p /workspace/Wonder3D/sam_pt && \
    mkdir -p /workspace/Wonder3D/models

# Download SAM weights
RUN wget -O /workspace/Wonder3D/sam_pt/sam_vit_h_4b8939.pth \
    https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth

# Download Stable Diffusion 2.1 weights
RUN wget -O /workspace/Wonder3D/models/v2-1_768-ema-pruned.safetensors \
    https://huggingface.co/stabilityai/stable-diffusion-2-1/resolve/main/v2-1_768-ema-pruned.safetensors?download=true


