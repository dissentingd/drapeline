# FashionCraft's window on a virtual display, with the GPU, for unattended runs.
# FashionCraft's headless MCP mode simulates on the CPU only and refuses renders, so drapeline
# drives the window itself (fashioncraft PROJECT, then fashioncraft-cli mcp) on Xvfb.
# Needs the NVIDIA Container Toolkit on the host: Vulkan in the container then sees the GPU.
FROM ubuntu:24.04

ARG FC_VERSION=0.2.9
ENV DEBIAN_FRONTEND=noninteractive \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=all \
    DISPLAY=:99 \
    XDG_RUNTIME_DIR=/tmp/xdg-app \
    FASHIONCRAFT_DIR=/opt/fashioncraft-app/bin \
    PATH=/opt/fashioncraft-app/bin:$PATH \
    PYTHONPATH=/opt/drapeline

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl tini xvfb xauth x11-utils procps python3 python3-numpy \
        libvulkan1 vulkan-tools \
        libx11-6 libx11-xcb1 libxcursor1 libxrandr2 libxi6 libxkbcommon0 libxkbcommon-x11-0 \
        libwayland-client0 libwayland-cursor0 libwayland-egl1 libegl1 libgl1 libfontconfig1 libdbus-1-3 \
    && rm -rf /var/lib/apt/lists/*

# The official release, checked against its published SHA256SUMS
RUN set -eux; base=https://github.com/opopina/fashioncraft/releases/download/v${FC_VERSION}; \
    cd /tmp; f=fashioncraft-${FC_VERSION}-linux-x86_64.tar.gz; \
    curl -fsSLO $base/$f; curl -fsSLO $base/SHA256SUMS.txt; \
    grep " $f\$" SHA256SUMS.txt | sha256sum -c -; \
    mkdir -p /opt/fashioncraft-app; tar xzf $f -C /opt/fashioncraft-app; \
    rm -f $f SHA256SUMS.txt; ls /opt/fashioncraft-app/bin

COPY drapeline /opt/drapeline/drapeline
COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod +x /usr/local/bin/entrypoint.sh \
    && printf '#!/bin/sh\nexec python3 -m drapeline "$@"\n' > /usr/local/bin/drapeline \
    && chmod +x /usr/local/bin/drapeline

# A non-root user (uid 1000); match it to the owner of the mounted work folder
RUN usermod -l app -d /home/app -m ubuntu && groupmod -n app ubuntu \
    && mkdir -p /work && chown -R app:app /work /home/app
USER app
# Agents may drive the window and it never checks for updates (a prompt would stop an unattended
# window): what drapeline run sets per run, here also the default for anything else in the image
RUN python3 -c "import json, os; from drapeline.window import PREFERENCES; d = os.path.expanduser('~/.local/share/fashioncraft/session'); os.makedirs(d, exist_ok=True); json.dump(PREFERENCES, open(os.path.join(d, 'preferences.json'), 'w'), indent=1)"
WORKDIR /work
ENTRYPOINT ["/usr/bin/tini", "--", "/usr/local/bin/entrypoint.sh"]
CMD ["sleep", "infinity"]
