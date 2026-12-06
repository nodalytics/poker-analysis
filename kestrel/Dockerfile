# syntax=docker/dockerfile:1
# Kestrel's server (kestreld) with the 9-max networks, the web app and the self-test, for the lab and CI.
# Build from the repo root (the networks live in research/models):
#   docker build -f kestrel/Dockerfile -t kestrel .
# The heads-up data pack (80 MB) is not in the image: mount it at /data/pack (heads-up tables need it, and so does
# the self-test).

FROM ubuntu:24.04 AS build
RUN apt-get update && apt-get install -y --no-install-recommends g++ cmake ninja-build libssl-dev git ca-certificates \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY kestrel/ kestrel/
COPY research/models/ninemax/nm51/net.bin research/models/ninemax/nm51/net.json research/models/ninemax/nm51/
COPY research/models/ninemax/nm51-pro/net.bin research/models/ninemax/nm51-pro/net.json research/models/ninemax/nm51-pro/
COPY research/models/ninemax/nm25-pro/net.bin research/models/ninemax/nm25-pro/net.json research/models/ninemax/nm25-pro/
COPY research/models/ninemax/nm46-pro/net.bin research/models/ninemax/nm46-pro/net.json research/models/ninemax/nm46-pro/
COPY research/models/ninemax/nm51-pro2/net.bin research/models/ninemax/nm51-pro2/net.json research/models/ninemax/nm51-pro2/
COPY research/models/ninemax/nm46/net.bin research/models/ninemax/nm46/net.json research/models/ninemax/nm46/
COPY research/models/ninemax/nm25/net.bin research/models/ninemax/nm25/net.json research/models/ninemax/nm25/
COPY research/models/ninemax/nm17/net.bin research/models/ninemax/nm17/net.json research/models/ninemax/nm17/
COPY research/models/ninemax/nm30/net.bin research/models/ninemax/nm30/net.json research/models/ninemax/nm30/
COPY research/models/ninemax/nm37/net.bin research/models/ninemax/nm37/net.json research/models/ninemax/nm37/
# portable x86-64 code (no -march=native): CI builds the image on one machine and the lab runs it on another
RUN cmake -S kestrel -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DKESTREL_QT=OFF -DKESTREL_DATA=/src/research \
          -DCMAKE_INSTALL_PREFIX=/opt/kestrel \
    && cmake --build build \
    && cmake --install build \
    && cp kestrel/connectors/*.yaml /opt/kestrel/share/kestrel/connectors/

FROM ubuntu:24.04
RUN apt-get update && apt-get install -y --no-install-recommends libssl3t64 libgomp1 ca-certificates curl \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 kestrel \
    && mkdir -p /data && chown kestrel /data
COPY --from=build /opt/kestrel /opt/kestrel
USER kestrel
# /data holds everything that must survive a new image: kestrel.db, sessions, the access token and the pack
ENV HOME=/home/kestrel XDG_CONFIG_HOME=/data/config XDG_DATA_HOME=/data PATH=/opt/kestrel/bin:$PATH
VOLUME /data
WORKDIR /data
EXPOSE 8890
HEALTHCHECK --interval=60s --timeout=5s CMD curl -fs http://127.0.0.1:8890/v1/health || exit 1
ENTRYPOINT ["kestreld"]
# the same port inside and out: the server checks the Host header, port included (DNS rebinding)
CMD ["serve", "--port", "8890", "--lan", "on", "--ws-port", "0", "--tcp-port", "0", \
     "--web", "/opt/kestrel/share/kestrel/web", "--assets", "/opt/kestrel/share/kestrel/assets", \
     "--connectors", "/opt/kestrel/share/kestrel/connectors", "--models", "/opt/kestrel/share/kestrel/models/ninemax", \
     "--pack", "/data/pack", "--out", "/data/sessions", "--db", "/data/kestrel.db", \
     "--connector-edits", "token"]
# --connector-edits token: every request reaches the container from Docker's network, never from 127.0.0.1, so without it
# no one could add a connector from the app; with it, any device holding the access token can (added ones are kept in
# /data/config/kestrel/connectors, in the volume)
