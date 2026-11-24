# scrolllab

scrolllab fetches chunk-aligned crops of Vesuvius Challenge segments, with their ink labels and supervision masks, so that work fits a 20 GB GPU session.
`uv run python -m scrolllab.crop --segment phercparis4/w00_20231016151002 --level 2 --window 960,3700,3712,6528 --out data/` writes one crop as an OME-Zarr under `data/`.
`w00_20231016151002_inklabels.tif` and `w00_20231016151002_supervision_mask.tif` are both 32249 x 51380, uint8, LZW.
The scan data is licensed CC BY-NC 4.0 by Vesuvius Challenge and is not redistributed here; revealed text is not published without Vesuvius Challenge's approval.
