# Local machine overrides (not committed): copy to docker-compose.override.yml
#   cp docker-compose.override.yml.tpl docker-compose.override.yml
services:
  subtitler:
    build:
      args:
        - HTTP_PROXY=http://192.168.2.3:6665
        - HTTPS_PROXY=http://192.168.2.3:6665
        - UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple
    volumes:
      # append :z on Fedora/RHEL so SELinux lets the container write here
      - /home/laurent/app/models/huggingface:/app/models
      - ./jobs:/app/jobs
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
