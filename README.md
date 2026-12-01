# scrolllab

scrolllab fetches chunk-aligned crops of Vesuvius Challenge segments, with their ink labels and supervision masks, so that work fits a 20 GB GPU session.
`uv run python -m scrolllab.crop --segment phercparis4/w00_20231016151002 --level 2 --window 960,3700,3712,6528 --out data/` writes one crop as an OME-Zarr under `data/`.
`uv run modal run scrolllab/modal_app.py --seed 42 --step 20000` runs villa's pretrained ink model on w035 on Modal.
`--segment <segment> --src s3://<bucket>/<segment>.zarr/` syncs that segment's level 2 instead, pools it to 9 µm on Modal and writes `data/runs/<segment>_seed42_step<step>/`.
`data/runs/w035_seed42_step20000/` receives the prediction TIFF, `run.json` and `rescaled.png`.
`uv run python -m scrolllab.score --pred <tif> --labels <segment>_inklabels.zarr --mask <segment>_<mask>.zarr` prints the balanced accuracy and AUC inside the mask as one JSON line; `--check-disjoint <supervision>.zarr <validation>.zarr` prints how many pixels two masks share.
`uv run python -m scrolllab.holdbacks --check` fetches each hold-back's missing supervision mask from `ink_9um` into `data/labels/`, prints its validation, supervision and shared pixel counts as one JSON line, and exits 1 if any hold-back's masks overlap.
`uv run python -m scrolllab.board --runs <seed>@<step>,ensemble@<step>,ens(<seed>@<step>,...)` infers and scores each run on each hold-back named in `data/holdbacks.json`, or in `--sources <json>` if given, and keeps one line per run in `results/board.jsonl`; each score carries its 95% block-bootstrap range; `+tta` and `+layers=<A>-<B>` after an entry add mirror TTA and the depth window `[A, B)`; `--again` reruns runs already there, `--rescore` rescores every line from its saved prediction without Modal and `--table` prints the board as markdown.
`uv run python -m scrolllab.h2h tiles|crop|score [--table]` picks 40 non-overlapping 256 x 256 w029 tiles inside the validation mask, 20 with over 10% ink, into `data/h2h/tiles.json`; `crop --runs <seed>@<step>,ensemble@<step>` cuts those runs' predictions to the tiles as stages under `data/h2h/<run>/`, `score` scores every stage there with its tile-resampled 95% range into `results/h2h.json` and `--table` prints that as markdown.
`uv run python -m scrolllab.pool --segment <segment> --src s3://<bucket>/<segment>.zarr --out data/` averages each 4 z-slices of the 2.399 µm level 2 into `data/<segment>_9um.zarr` for `ink_9um`.
`w00_20231016151002_inklabels.tif` and `w00_20231016151002_supervision_mask.tif` are both 32249 x 51380, uint8, LZW.
The scan data is licensed CC BY-NC 4.0 by Vesuvius Challenge and is not redistributed here; revealed text is not published without Vesuvius Challenge's approval.
