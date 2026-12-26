# OceanEmbed

Reconstructing subsurface ocean temperature (0-1000 m) in the North Indian Ocean
from surface satellite observations using deep learning.

## Data
GLORYS reanalysis (target), OSTIA SST, DUACS sea level and geostrophic currents
(all from Copernicus Marine). Region: 5-30N, 45-78E (Arabian Sea), 0.25 degree, daily.

## Status
- Data pipeline (download, harmonize to 0.25 degree, 15 depths): done
- Baselines (climatology, ridge): in progress
- Neural embedding model: planned

## Usage
python src/build_dataset.py   # set OE_YEARS and OE_MONTHS environment variables