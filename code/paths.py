"""Locations of the input data, intermediate files, trained models and third-party code.
DATA, WORK and THIRD_PARTY can be set with the environment variables FPPFN_DATA, FPPFN_WORK and FPPFN_THIRD_PARTY."""

import os, pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = os.environ.get("FPPFN_DATA", str(ROOT / "data"))
WORK = os.environ.get("FPPFN_WORK", str(ROOT / "work"))
MODELS = str(ROOT / "models")
RESULTS = str(ROOT / "results")
THIRD_PARTY = os.environ.get("FPPFN_THIRD_PARTY", str(ROOT / "third_party"))
CODE = str(ROOT / "code")
os.makedirs(WORK, exist_ok=True)
