# The validation studies (Appendix G) in a container. Build from the repository root:
#   docker build -f validation/Dockerfile -t model-selection-validation .
# Run, with ROOT the folder that holds camels_data (and where selection_output is written):
#   docker run --rm -v ROOT:/work model-selection-validation small_scale_study setup
# See validation/README.md.
FROM python:3.12-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends gfortran \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY model_selection ./model_selection
RUN pip install --no-cache-dir .

COPY validation ./validation
# The SAC-SMA / Snow-17 build: NCAR's code at a fixed commit, downloaded and compiled here.
RUN python -m validation.sacsma.build_model --fc gfortran --out /opt/sacsma

ENV SACSMA_EXE=/opt/sacsma/Snow17SacUH \
    VALIDATION_ROOT=/work \
    PYTHONUNBUFFERED=1
WORKDIR /work
ENTRYPOINT ["python", "-m", "validation"]
CMD ["--help"]
