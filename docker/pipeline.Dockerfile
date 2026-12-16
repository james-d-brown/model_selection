# The selection pipeline in a container: runs from a run file over many basins (model_selection.batch).
# Built and run through docker/compose.yaml; see docker/README.md. Layers run from the least to the most
# often changed, so that a change to the package's code rebuilds only the last layers.
FROM python:3.12-slim

WORKDIR /app
# 1. the dependencies, from pyproject.toml alone (an empty package and empty README and LICENSE stand
#    in, then are removed, so that only a change to pyproject.toml rebuilds this layer).
#    pip's downloads are kept between builds in BuildKit's cache, outside the image.
COPY pyproject.toml ./
RUN --mount=type=cache,target=/root/.cache/pip \
    mkdir model_selection && touch model_selection/__init__.py README.md LICENSE \
 && pip install ".[batch]" && pip uninstall -y model_selection && rm -rf model_selection build README.md LICENSE

# 2. the package itself
COPY README.md LICENSE ./
COPY model_selection ./model_selection
RUN pip install --no-cache-dir --no-deps .

ENV ROOT=/work \
    PYTHONUNBUFFERED=1
WORKDIR /work
ENTRYPOINT ["python", "-m", "model_selection.batch"]
