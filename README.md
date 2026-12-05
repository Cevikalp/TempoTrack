# TempoTrack: Temporal One-Stream Tracking with Global Re-detection

TempoTrack extends the one-stream Transformer tracker OSTrack with two parts:

- **Temporal input.** One Vision Transformer jointly encodes the first-frame template, a recent template,
  and the previous and current frames. Both frames are cut with the same search window. A learnable target
  embedding marks the previous box. *Drift-robust training* shows the network wrong, shifted and missing
  marks, so it re-finds the target from the templates instead of following its own mark.
- **Global re-detection.** A DINOv2 ViT-B/14 re-detector, adapted with LoRA, has a presence token and a
  784×588 whole-frame canvas. It checks the tracker, restarts it when the target is lost, and reports
  when the target is absent.

The large models use a frozen **DINOv3 ViT-L/16** (or DINOv2 ViT-L/14) encoder adapted with LoRA
(rank 64). After training, the LoRA weights are merged in, so the tracker runs as a plain ViT-L.

![TempoTrack overview](assets/method_overview.png)

*Overview of TempoTrack. (a) The first-frame template Z<sub>1</sub>, a recent template Z<sub>2</sub>, and
the previous and current frames X<sub>t-1</sub>, X<sub>t</sub> (cut with one search window) are encoded
jointly by one ViT; tokens inside the previous box get a target embedding, and the search tokens least
attended by the template center are removed at three stages. A center head gives the box and its score.
(b) Drift-robust training shows the network clean, shifted, missing and wrong marks. (c) The global
re-detector searches the whole frame; its presence score verifies the tracker, restarts it when the target
is lost, and reports when the target is absent. (Sizes shown for ViT-B/16.)*

> Paper under review. Code and models are released for research use.

## Results

Results of the four released models. All numbers in %; the best value of each measure is in bold.

| Benchmark | Measures | DINOv3, GOT-10k only<br>`tempotrack_dino3L_got` | DINOv3, all datasets<br>`tempotrack_dino3L_all` | DINOv2, GOT-10k only<br>`tempotrack_dino2L_got` | DINOv2, all datasets<br>`tempotrack_dino2L_all` |
|---|---|---|---|---|---|
| GOT-10k (one-shot) | AO / SR<sub>0.5</sub> / SR<sub>0.75</sub> | **81.7** / **90.9** / **81.9** | – | 80.6 / 89.3 / 81.5 | – |
| TrackingNet | AUC / P<sub>norm</sub> / P | **86.2** / **90.6** / **86.4** | – | 86.1 / 90.5 / 86.3 | – |
| LaSOT | AUC / P<sub>norm</sub> / P | – | **75.3** / **84.6** / **82.3** | – | **75.3** / 84.3 / 82.1 |
| NfS (30 fps) | AUC / P<sub>norm</sub> / P | – | 69.3 / **87.1** / 85.5 | 68.3 / 86.0 / 84.1 <sup>*</sup> | **69.6** / **87.1** / **85.9** |
| UAV123 | AUC / P<sub>norm</sub> / P | – | 71.6 / 85.0 / 89.6 | **72.5** / **86.2** / **91.2** <sup>*</sup> | 71.5 / 84.8 / 89.5 |
| TNL2K | AUC / P<sub>norm</sub> / P | – | 61.0 / 70.0 / 65.2 | **62.1** / **71.6** / **67.4** <sup>*</sup> | 61.3 / 70.4 / 66.2 |

Settings:

- **GOT-10k and TrackingNet:** tracker alone. The DINOv2 model uses the template update on TrackingNet
  (85.6 without it).
- **LaSOT, NfS, UAV123 and TNL2K:** with the global re-detector (`redetector_d`) and the template update
  (`data_specs/fusion_chosen_D.json`).
- <sup>*</sup> The DINOv2 model trained on GOT-10k only, with the same re-detector and template update, gives our
  best results on UAV123 and TNL2K. As this setting was identified from the test results, the paper lists it
  separately; its main results on these benchmarks are those of the models trained on all datasets.

GOT-10k and TrackingNet are scored by the official servers. LaSOT, NfS, UAV123 and TNL2K are scored with the
OSTrack / pytracking protocol in `test_lasot.py` and `test_extra.py`.

## Installation

```bash
conda create -n tempotrack python=3.10 -y && conda activate tempotrack
pip install torch==2.4.1 torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

The pre-trained encoders (`vit_large_patch16_dinov3.lvd1689m`, `vit_large_patch14_dinov2.lvd142m`,
`vit_base_patch14_dinov2.lvd142m`) are downloaded by timm from the Hugging Face Hub on first use.

## Data

Run all scripts from the repository root. Put (or symlink) the datasets under `data/`:

```
data/
  got10k/train/  got10k/val/  got10k/test/
  LaSOT/<class>/<class>-<n>/...
  TrackingNet/TRAIN_0 ... TRAIN_11, TEST
  coco/train2014, coco/annotations/instances_train2014.json
  NfS/  UAV123/  DTB70/  TNL2K/        (evaluation only)
```

## Models

Download the `.pth` files into `models/`. The matching `.json` settings files are already in the repository.

| File | Model | Training data | Size | Link |
|---|---|---|---|---|
| `tempotrack_dino3L_got.pth` | TempoTrack-L (DINOv3), for GOT-10k / TrackingNet | GOT-10k train | 1.35 GB | [Google Drive](https://drive.google.com/file/d/1uOXa4BVCP9q-nUYAQIeVA1dbvCDtYGPP/view?usp=sharing) |
| `tempotrack_dino3L_all.pth` | TempoTrack-L (DINOv3), for LaSOT / NfS / UAV123 / TNL2K | GOT-10k, LaSOT, TrackingNet, COCO | 1.35 GB | [Google Drive](https://drive.google.com/file/d/1wtueONWyxu1XhaRCq7gGsZS6sgeaQR2D/view?usp=sharing) |
| `redetector_d.pth` | global re-detector (DINOv2 ViT-B/14 + LoRA) | GOT-10k, LaSOT, TrackingNet | 0.40 GB | [Google Drive](https://drive.google.com/file/d/1XcEmjR4k8t4wsdzI9aulrbwe6DJtn7Jl/view?usp=sharing) |
| `tempotrack_dino2L_got.pth` | TempoTrack-L (DINOv2), GOT-10k AO 80.6 | GOT-10k train | 1.36 GB | [Google Drive](https://drive.google.com/file/d/1OP0fz5VENUIntZyLWeD2iKhK5SuUfERn/view?usp=sharing) |
| `tempotrack_dino2L_all.pth` | TempoTrack-L (DINOv2), LaSOT AUC 75.3 | GOT-10k, LaSOT, TrackingNet, COCO | 1.36 GB | [Google Drive](https://drive.google.com/file/d/1nTbgh7pOQ-722jux2fUyN0GQcoSvH7-z/view?usp=sharing) |

Check the downloads with `cd models && sha256sum -c SHA256SUMS`.

## Track your own video

`track_video.py` tracks one target in a folder of frames or in a video file. Open it in your editor,
set the three settings at the top and press **Run** (or run `python track_video.py`):

```python
VIDEO_DIR = "test_sample"   # folder with the frames and first_frame_box.txt, or a video file
MODEL = "dino3L_all"        # see MODELS in the script
SHOW = True                 # show the tracking in a window (press q to stop)
```

- **Frames:** `.jpg`, `.png`, `.bmp`, `.tif` or `.webp`, in the order of the numbers in their names, so
  frames extracted with ffmpeg (`frame_1.png`, `frame_2.png`, ..., `frame_10.png`) work as they are. They
  can also be in a subfolder (e.g. `img/`).
- **Video files:** `.mp4`, `.avi`, `.mov`, `.mkv`, ... are read directly; nothing has to be extracted.
- **`first_frame_box.txt`:** the target in the first frame, as `x,y,w,h` in pixels (top-left corner,
  width, height), e.g. `368,197,108,35`. For a video file, put it next to the video or name it
  `<video name>.txt`.
- **Models:** `dino3L_all` (DINOv3, with the global re-detector; best for long videos), `dino3L_all_fast`
  (the same without the re-detector, about 2.5x faster), `dino3L_got` (trained on GOT-10k only), and the
  DINOv2 versions `dino2L_all`, `dino2L_all_fast` and `dino2L_got`. Their `.pth` files must be in `models/`
  (`redetector_d.pth` too for the models with the re-detector).
- **Output:** `results_<MODEL>/boxes.txt` in the frame folder (for a video file:
  `<video name>_results_<MODEL>/` next to it), one `x,y,w,h` line per frame, and `video.mp4` (the frames
  with the tracked box).

`test_sample/` contains the first 300 frames of the LaSOT test video `goldfish-3`
([LaSOT](http://vision.cs.stonybrook.edu/~lasot/), for research use) to try the script. A CUDA GPU is needed.

## Testing

```bash
# GOT-10k test (4 GPUs), then zip for the server
for i in 0 1 2 3; do V6_WEIGHTS=models/tempotrack_dino3L_got python test_got10k.py --gpu $i --shard $i/4 --name TempoTrack_got & done; wait
python test_got10k.py --zip --name TempoTrack_got

# TrackingNet test, tracker alone
for i in 0 1 2 3; do V6_WEIGHTS=models/tempotrack_dino3L_got python test_trackingnet.py --gpu $i --name TempoTrack_tn & done; wait
python test_trackingnet.py --zip --name TempoTrack_tn

# LaSOT test with the global re-detector and template update
export V6_WEIGHTS=models/tempotrack_dino3L_all REDET_WEIGHTS=models/redetector_d.pth
CFG=$(cat data_specs/fusion_chosen_D.json)
for i in 0 1 2 3; do python test_lasot.py --name TempoTrack_lasot --gpu $i --oracle --cfg "$CFG" & done; wait
python test_lasot.py --name TempoTrack_lasot --report

# NfS / UAV123 / TNL2K (same setting as LaSOT)
for i in 0 1 2 3; do python test_extra.py --dataset uav123 --name TempoTrack --gpu $i --oracle --cfg "$CFG" & done; wait
python test_extra.py --dataset uav123 --name TempoTrack --report
```

Several processes can work on one test set at once. They share the sequences through lock files, and a
stopped run resumes where it stopped.

## Training

Four V100 16 GB GPUs, fp16.

```bash
# TempoTrack-L (DINOv3), GOT-10k only (80 epochs)
python main_train_temp_track_got10k_dinov3.py

# TempoTrack-L (DINOv3), all datasets (initialised from the GOT-10k model, 80 epochs)
TT_INIT_FROM=models/model_epoch_got_dino3L_ep49.pth TT_INIT_EPOCHS=80 python main_train_temp_track_all_datasets_dinov3.py

# global re-detector
REDET_GPUS=0,1,2,3 REDET_BS=9 python main_train_redetector_d.py
```

The DINOv2 variants use `main_train_temp_track_*_dinov2.py`. All hyper-parameters are at the top of each
script.

## Citation

```bibtex
@article{tempotrack,
  title  = {TempoTrack: Temporal One-Stream Tracking with Global Re-detection},
  author = {TBA},
  year   = {2026}
}
```

## Acknowledgements

The code builds on ideas and conventions from [OSTrack](https://github.com/botaoye/OSTrack),
[LoRAT](https://github.com/LitingLin/LoRAT), [pytracking](https://github.com/visionml/pytracking) and the
[GOT-10k toolkit](https://github.com/got-10k/toolkit) (`data_specs_extra/uav123.json`). The encoders come
from [DINOv2](https://github.com/facebookresearch/dinov2), [DINOv3](https://github.com/facebookresearch/dinov3)
and [VideoMAE V2](https://github.com/OpenGVLab/VideoMAEv2) through [timm](https://github.com/huggingface/pytorch-image-models).

## License

MIT, see [LICENSE](LICENSE). The pre-trained encoders keep their own licenses.
