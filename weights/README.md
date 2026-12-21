# Model weights

`config.yaml` reads two files from this folder.

| File | Source | In git |
|---|---|---|
| `yolo26_canopy_best.pt` | YOLO26 detector fine-tuned for wheat canopy boxes (5.5 MB) | yes |
| `sam2.1_hiera_tiny.pt` | SAM 2.1 Hiera-tiny base checkpoint from Meta (156 MB) | no (download) |

## SAM2 checkpoint

Download the SAM 2.1 tiny checkpoint from the official SAM 2 repository
(https://github.com/facebookresearch/sam2, section "Download Checkpoints") and save it as
`weights/sam2.1_hiera_tiny.pt`.

SHA-256 of the file used for the manuscript:
`7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69`

MVER uses the vanilla checkpoint with a box prompt (`ml_sam2_point_checkpoint: null`). No
fine-tuned SAM2 decoder is needed.

## YOLO26 detector

SHA-256 of `yolo26_canopy_best.pt`:
`c17733f9a2798ddf4fb0e6391d4e9d52a2c8f2e017f84bcd1ed57c55f02d1da0`

To train your own, see `pipeline/05_ml_canopy/canopy_segment/yolo26/README.md` and set
`processing.ml_yolo_weights` in the config.
