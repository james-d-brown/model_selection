# The validation studies (docs/methods.md, Appendix G) in a container. Built and run through
# docker/compose.yaml; see docker/README.md. Layers run from the least to the most often changed, so that a
# change to the package's or the studies' code rebuilds only the last layers.
FROM python:3.12-slim

# 1. the compiler
RUN apt-get update \
 && apt-get install -y --no-install-recommends gfortran \
 && rm -rf /var/lib/apt/lists/*

# 1b. R and the gumboot package (Clark et al., 2021), pinned, for the published comparators of G.8
#     (validation/c11/comparators.py): gumboot's dependencies from Debian, gumboot itself from CRAN
RUN apt-get update \
 && apt-get install -y --no-install-recommends r-base-core r-cran-dplyr r-cran-ggplot2 r-cran-lubridate \
      r-cran-stringr r-cran-ncdf4 r-cran-reshape2 \
 && rm -rf /var/lib/apt/lists/* \
 && Rscript -e 'for (u in c("https://cloud.r-project.org/src/contrib/gumboot_1.0.2.tar.gz", "https://cloud.r-project.org/src/contrib/Archive/gumboot/gumboot_1.0.2.tar.gz")) { try(install.packages(u, repos = NULL, type = "source")); if (requireNamespace("gumboot", quietly = TRUE)) break }' \
 && Rscript -e 'library(gumboot); stopifnot(packageVersion("gumboot") == "1.0.2")'

# 2. the SAC-SMA / Snow-17 model: NCAR's code at a fixed commit, downloaded and compiled (needs only its build
#    script, so it is rebuilt only when that script changes)
WORKDIR /app
COPY validation/sacsma/build_model.py ./build/build_model.py
RUN python build/build_model.py --fc gfortran --out /opt/sacsma && rm -rf build

# 3. the dependencies, from pyproject.toml alone (an empty package and empty README and LICENSE stand
#    in, then are removed, so that only a change to pyproject.toml rebuilds this layer).
#    pip's downloads are kept between builds in BuildKit's cache, outside the image.
COPY pyproject.toml ./
RUN --mount=type=cache,target=/root/.cache/pip \
    mkdir model_selection && touch model_selection/__init__.py README.md LICENSE \
 && pip install ".[batch]" && pip uninstall -y model_selection && rm -rf model_selection build README.md LICENSE

# 3b. the C compiler, for the kernel sums of the partial informational correlation comparator (validation/c11/pic.py),
#     matplotlib, for the studies' figures (validation/c11/scoring.py, difficulty.py), and xarray with netCDF4, for the
#     benchmark simulations (<gage>_benchmark_models.nc, HDF5-based netCDF) read by the fully synthetic tests
#     (validation/fully_synthetic: study record, realism, build)
RUN apt-get update \
 && apt-get install -y --no-install-recommends gcc libc6-dev \
 && rm -rf /var/lib/apt/lists/*
RUN --mount=type=cache,target=/root/.cache/pip pip install matplotlib xarray netCDF4

# 4. the package and the studies
COPY README.md LICENSE ./
COPY model_selection ./model_selection
RUN pip install --no-cache-dir --no-deps .
COPY validation ./validation
RUN mkdir -p /opt/pic && gcc -O3 -shared -fPIC -o /opt/pic/libpic.so validation/c11/pic_kernel.c -lm

ENV SACSMA_EXE=/opt/sacsma/Snow17SacUH \
    PIC_LIB=/opt/pic/libpic.so \
    PYTHONPATH=/app \
    ROOT=/work \
    PYTHONUNBUFFERED=1
WORKDIR /work
ENTRYPOINT ["python", "-m", "validation"]
