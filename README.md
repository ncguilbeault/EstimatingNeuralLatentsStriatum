# Estimating Neural Latents from Striatal Neuropixel Recordings

This repo provides an example for how to estimate latents from Neuropixel recordings of striatum using linear dynamical systems.

## Running the example

- Recommended: install `uv` following the instructions [here](https://docs.astral.sh/uv/getting-started/installation/).
- Download the dataset from zenodo. Run `uv tool run zenodo_get -d https://doi.org/10.5281/zenodo.15282614 -g StriatalNeuropixelRecordings.zip -o data`
- Unzip the dataset. Run `unzip -d data/StriatalNeuropixelRecordings data/StriatalNeuropixelRecordings.zip`
- Run the python script with `uv run estimate_latents.py`