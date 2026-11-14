# Local machine overrides (not committed): copy to docker-compose.override.yml
#   cp docker-compose.override.yml.tpl docker-compose.override.yml
services:
  subtitler:
    build:
      args:
        - HTTP_PROXY=http://192.168.2.3:6665
        - HTTPS_PROXY=http://192.168.2.3:6665
        - UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple
        # GPU STT: pulls cuBLAS 12 into the image (~600MB wheel). Set to 0 for a
        # slim CPU-only image.
        - WITH_GPU=1
    volumes:
      # append :z on Fedora/RHEL so SELinux lets the container write here
      - /home/laurent/app/models/huggingface:/app/models
      - ./jobs:/app/jobs
      # cheaper alternative to WITH_GPU=1 when the host already has CUDA 12:
      # - /usr/lib/x86_64-linux-gnu/libcublas.so.12:/usr/lib/x86_64-linux-gnu/libcublas.so.12:ro
      # - /usr/lib/x86_64-linux-gnu/libcublasLt.so.12:/usr/lib/x86_64-linux-gnu/libcublasLt.so.12:ro
    environment:
      - NVIDIA_VISIBLE_DEVICES=all
      # runtime proxy, needed the first time the container downloads whisper weights
      # - HTTP_PROXY=http://192.168.2.3:6665
      # - HTTPS_PROXY=http://192.168.2.3:6665
    # podman >= 4.1 reads this as --device nvidia.com/gpu=all
    devices:
      - nvidia.com/gpu=all
    # docker only (podman-compose ignores deploy.resources, keep one or the other):
    # deploy:
    #   resources:
    #     reservations:
    #       devices:
    #         - driver: nvidia
    #           count: all
    #           capabilities: [gpu]
