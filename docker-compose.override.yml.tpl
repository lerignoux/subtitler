# Local machine overrides (not committed): copy to docker-compose.override.yml
#   cp docker-compose.override.yml.tpl docker-compose.override.yml
#
# Two proxies, and they are not the same thing:
#   build args   -> used while the image is built (apt, pip, tools/fetch_wasm.sh)
#   environment  -> used by the running container, which downloads the whisper and
#                   Qwen weights from huggingface the first time a job needs them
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
    environment:
      # without these, a fr/zh job dies when it fetches Qwen/Qwen3-4B-Instruct-2507
      - HTTP_PROXY=http://192.168.2.3:6665
      - HTTPS_PROXY=http://192.168.2.3:6665
      - NO_PROXY=localhost,127.0.0.1
      # another translator, or a wider context window, without rebuilding:
      # - SUBTITLER_MT_MODEL=Qwen/Qwen3-1.7B
      # - SUBTITLER_MT_CONTEXT=4
      # ... or a translator too big for this container's GPU, answered by another
      # container: see docker-compose.mt.yml (SUBTITLER_MT_SERVER=http://hy-mt3:8080)
      # socks5 is fine for curl but python requests needs pysocks, prefer the http one
      # - ALL_PROXY=socks5://192.168.2.3:6666
      - NVIDIA_VISIBLE_DEVICES=all
    volumes:
      # append :z on Fedora/RHEL so SELinux lets the container write here
      - /home/laurent/app/models/huggingface:/app/models
      - ./jobs:/app/jobs
      # python-only edits on a branch: skip the rebuild (~5 min), restart the
      # container instead. Uncomment during development, leave it off for releases.
      # - ./subtitler:/app/subtitler/subtitler:ro
      # cheaper alternative to WITH_GPU=1 when the host already has CUDA 12:
      # - /usr/lib/x86_64-linux-gnu/libcublas.so.12:/usr/lib/x86_64-linux-gnu/libcublas.so.12:ro
      # - /usr/lib/x86_64-linux-gnu/libcublasLt.so.12:/usr/lib/x86_64-linux-gnu/libcublasLt.so.12:ro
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
