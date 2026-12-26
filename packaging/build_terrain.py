"""Write the elevation grid that ships inside the app: python packaging/build_terrain.py build/dem_conus.npz"""

import importlib.util
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location("fetch", Path(__file__).resolve().parents[1] / "experiments/fetch.py")
fetch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fetch)
Path(sys.argv[1]).parent.mkdir(parents=True, exist_ok=True)
fetch.terrain(Path(sys.argv[1]))
