# src/config.py: 
import os
from pathlib import Path

ON_COLAB = os.path.exists("/content")

if ON_COLAB:
    ROOT = Path("/content/drive/MyDrive/OceanEmbed")
else:
    ROOT = Path(__file__).resolve().parent.parent   # the OceanEmbed folder

DATA = ROOT / "data" / "processed"
ART = ROOT / "artifacts"
RAW = ROOT / "data" / "raw"

BOX = dict(minimum_longitude=45, maximum_longitude=78,
           minimum_latitude=5,  maximum_latitude=30)
START, END = "2018-01-01", "2018-03-31"
DEPTHS = [0, 5, 10, 20, 30, 50, 75, 100, 125, 150, 200, 300, 500, 700, 1000]
GRID_STEP = 0.25