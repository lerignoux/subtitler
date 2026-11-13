# Local machine overrides (not committed): proxy for build, GPU, model cache.
services:
  subtitler:
    build:
      args:
        - HTTP_PROXY=http://192.168.2.3:6665
        - HTTPS_PROXY=http://192.168.2.3:6665
        - UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple
    volumes:
      - /home/laurent/app/models/huggingface:/app/models
    environment:
      - NV_GPU=all
    devices:
      - nvidia.com/gpu=0
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
