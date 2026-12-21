# Supply an official Python 3.12 bookworm image by digest and a Debian snapshot.
# Preparation may use the network; all PDF execution is offline and digest-pinned.
ARG PYTHON_BASE
FROM ${PYTHON_BASE}
ARG PYTHON_BASE
ARG DEBIAN_SNAPSHOT
RUN python -c 'import re,sys; assert re.fullmatch(r"(?:public[.]ecr[.]aws/docker/library/)?python:3[.]12[.][0-9]+-slim-bookworm@sha256:[a-f0-9]{64}", sys.argv[1]), "A pinned official Python 3.12 bookworm base is required"' "${PYTHON_BASE}" \
    && python -c 'import re,sys; assert re.fullmatch(r"[0-9]{8}T[0-9]{6}Z", sys.argv[1]), "A dated Debian snapshot is required"' "${DEBIAN_SNAPSHOT}" \
    && printf 'deb [check-valid-until=no] https://snapshot.debian.org/archive/debian/%s/ bookworm main\n' "${DEBIAN_SNAPSHOT}" > /etc/apt/sources.list \
    && printf 'deb [check-valid-until=no] https://snapshot.debian.org/archive/debian/%s/ bookworm-updates main\n' "${DEBIAN_SNAPSHOT}" >> /etc/apt/sources.list \
    && printf 'deb [check-valid-until=no] https://snapshot.debian.org/archive/debian-security/%s/ bookworm-security main\n' "${DEBIAN_SNAPSHOT}" >> /etc/apt/sources.list \
    && rm -f /etc/apt/sources.list.d/debian.sources \
    && apt-get -o Acquire::Check-Valid-Until=false update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        texlive-latex-base texlive-latex-recommended texlive-latex-extra \
        texlive-fonts-recommended texlive-science python3-matplotlib \
    && dpkg-query -W > /usr/local/share/scientisttwo-paperorchestra-packages.txt \
    && rm -rf /var/lib/apt/lists/*
# PaperOrchestra PDF reader and 2x2 page grids. Only CPython 3.12 Linux
# ARM64 and x86-64 wheels are admitted. The package inventory includes both
# the Debian packages and the exact Python requirements with their hashes.
RUN printf '%s\n' \
    'PyMuPDF==1.27.2 --hash=sha256:1081235fcfad268d801cd73a7b69c629939e2c46ed4d97035cb1bb7b5b90dc54 --hash=sha256:917f4dd52daea504d5c60e1430c17d637b5014a43e66d068b4b356effe087dba' \
    'pypdf==6.21.4 --hash=sha256:33e4fb41ca352810eb4e9838aa0d82d6888a5f8bf682f43e99cce5faa666255c' \
    'numpy==2.2.6 --hash=sha256:f2618db89be1b4e05f7a1a847a9c1c0abd63e63a1607d892dd54668dd92faf87 --hash=sha256:fd83c01228a688733f1ded5201c678f0c53ecc1006ffbc404db9f7a899ac6249' \
    'opencv-python-headless==4.12.0.88 --hash=sha256:aeb4b13ecb8b4a0beb2668ea07928160ea7c2cd2d9b5ef571bbee6bafe9cc8d0 --hash=sha256:236c8df54a90f4d02076e6f9c1cc763d794542e886c576a6fee46ec8ff75a7a9' \
    > /tmp/pdf-requirements.txt \
    && python -m pip --isolated --disable-pip-version-check install --no-cache-dir --only-binary=:all: \
       --require-hashes -r /tmp/pdf-requirements.txt \
    && python -c 'import cv2, numpy, pymupdf, pypdf' \
    && cat /tmp/pdf-requirements.txt >> /usr/local/share/scientisttwo-paperorchestra-packages.txt \
    && rm /tmp/pdf-requirements.txt
ENV PYTHONDONTWRITEBYTECODE=1 HOME=/tmp TEXMFVAR=/tmp/texmf-var TEXMFCONFIG=/tmp/texmf-config
USER 65534:65534
WORKDIR /tmp
