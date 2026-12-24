# synthetic-data

Generates labeled synthetic brightfield frames of 2 µm polystyrene beads for training RF-DETR and YOLOv12, at the real microscope's pixel scale (0.045 µm/px) and frame size (3200x2200). It also measures the real videos it imitates, checks how many beads the current labels miss, writes tracked sequences for `verification/benchmark.py`, and runs the pilot that decides whether synthetic frames help. Tracked in issue #63.

## Setup

```bash
cd synthetic-data
uv sync
uv run pytest tests/ -v
```

- The repo's top-level `data` symlink must point at the dataset root (see the top-level README). The generator reads the raw recordings under `data/2um-automatic-particle-detection-lodestar-data/`, the labels in `data/2um-coco-merged/`, and the human-verified labels in `data/2um-human-verified/` (the extracted `RESULTS.zip`).
- LAMMPS (with the BROWNIAN package) is needed only for `lammps-scenes`: set `lammps.binary` in `config.yaml`, or `$LAMMPS_BINARY`, or put `lmp` on `PATH`. Tests that run it skip without it.
- The realism report's old-renderer comparison runs `verification/render.py` in `verification/.venv` (`uv sync` in `verification/`).

## Pipeline

Run from `synthetic-data/`, with `uv run python -m synthetic_data.cli <command>`. Outputs go to the gitignored `output/`.

| Step | Command | Writes | Time |
|---|---|---|---|
| 1. Measure the real videos | `measure` | `calibration/real-2um.yaml` | ~10 min |
| 2. Simulate bead positions | `lammps-scenes --ranks 6` | `output/lammps/scene_phi*.lammpstrj` | ~5 min |
| 3. Build the bead library | `build-library` | `output/library/bead-2um.npz` | ~2-3 h |
| 4. Generate training frames | `generate --run NAME --frames N --workers 12` | `output/synthetic/NAME/` | ~5 s/frame/core |
| 5. Check realism | `realism-report --old-renderer-dump output/lammps/scene_phi0.40_seed1.lammpstrj` | `output/realism/` | ~10 min |
| 6. Tracked sequences | `sequence --run NAME --frames N` | `output/sequences/NAME/` | ~5 s/frame |
| 7. Label coverage | `label-coverage` | `output/label_coverage/` | ~10 min |
| 8. Pilot | `pilot-calibrate`, `pilot-build`, `pilot-score` | `output/pilot/` | see below |

`check-config` validates `config.yaml` and prints it. Input problems (a bad config, a missing input, a refused video) exit with status 2 and a one-line message. Rerunning `generate` with the same run name resumes it; `output/synthetic/<run>/run.json` fingerprints the config, library, calibration targets and LAMMPS scenes, and a run made from different inputs (or asked for fewer frames than it holds) is refused rather than mixed. After a new library or measurement, `fit-appearance` (~20 s) ranks `optics.aberration_blur_px` and `compose.condenser_na` choices against the real beads; frames fit their bright-bead depth and illumination-offset mix automatically.

## How it works

- **Bead appearance** (`library.py`, `mie.py`): exact Mie scattering of a 1 µm-radius polystyrene sphere (n 1.59) in water, imaged by the NA 1.45 objective. Light scattered into water reaches the objective only up to NA 1.33, computed at 0.98 x 1.33. Images are averaged over the condenser aperture (a disk of illumination directions) and a 0.50-0.65 µm band. A 5 px Gaussian blur stands in for the aberration of imaging water through an oil objective. That gives the soft core and shallow ring of the real beads. The model also puts a light ring outside every bead, 3-6% of background around bright-centred beads and 14-29% around dark-centred ones, at every depth and condenser NA; real beads show 1-2% and under 1%. So the light beyond a bead's edge is compressed to the typical real height for its brightness (calibration `light_ring`). This is an empirical correction, not optics; the bead and its dark ring are untouched. Moving the disk's centre off axis shifts the bright spot, as in the real videos. It also moves a defocused bead's whole image sideways, by up to 10 px, so each image is recentred on its dark ring before use: a bead's label sits where the bead is seen, as in the real labels. The library holds images over depth (-2.5 to 4.0 µm), condenser NA (0.25-0.7) and illumination offset (0-0.2 NA), so frames need no Mie solve. `fit-appearance` ranks blur and condenser NA by how well the fitted bead mix (below) reproduces the real bright beads; frames use a 5 px blur at NA 0.32 and 0.4.
- **Scenes** (`geometry.py`, `lammps_runs.py`, `lammps/scene.in`): bead positions come from dedicated overdamped-Brownian LAMMPS runs in a periodic box larger than the 72x50 bead-diameter frame. Area fractions run from 0.1 to 0.6 (about 450-2,700 beads per frame; real frames hold 683-2,836 detected beads, and the detector undercounts dense packing). At 2 kT attraction the beads form touching branched clusters with voids, as in the real videos; above about 0.7 they would crystallize, which real frames never show. Positions can also come from random sequential addition. One length unit is one bead diameter, so the single pixel-scale value sets both bead size and spacing.
- **Composition** (`compose.py`): per frame, a condenser NA, illumination offset and direction, background level and gentle gradient are drawn. Per bead, an appearance class is drawn (bright or faint by default, by `compose.class_mix`), then a depth that gives that class. A bright bead's spot shift, brightness and outer fringe depend strongly on its depth, and real beads sediment, so bright depths and the frame's offset are not uniform: `fit_bright_mix` fits their weights so that, pooled over frames, the spot offset and centre contrast distributions and the isolated bead's mean radial profile match the real ones in the calibration file. Depths whose light ring is stronger than the real bright beads' 90th percentile (6.3% of background) are never used: between 0 and +0.3 µm the optics give a dim centre inside a light ring of 8-19%, which real dim beads lack. Dim beads come mostly from +3 to +4 µm instead. Faint and dark depths are uniform; real frames hold too few such beads to fit. `class_mix` sets the shares beads are drawn at. In dense scenes neighbours' light changes how a faint bead looks, so `generate` also prints the shares measured in the finished frames. Bead contrasts add up, then Poisson-like shot noise and read noise are applied in 12-bit units, the 4095 ceiling clips, and each frame is min-max stretched to 8 bits as `data-setup/extract_frames.py` does for the real frames.
- **One appearance rule** (`appearance.py`): label-free bead finding (trackpy on the background-normalized contrast, bright and dark passes), visibility (peak contrast over noise) and class (sign of the centre contrast, or faint) are computed the same way for real, synthetic and scored beads. A bright candidate must fall off by at least `min_side_dip` on every side of its centre, or, if faint, sit inside a closed dark ring. That rejects the empty background beside beads, which sits 2-10% above the local background because the beads' dark rings pull that down. On the verified 80% crops it finds 89% of the reviewers' 6,352 beads within half a diameter. On one frame from each of the 9 training videos, 89% of its detections match a LodeSTAR label (75% before the side test, 2026-12-23). It still accepts some gaps fully enclosed by beads' dark rings, misses some large beads when the candidate is off-centre, and finds real dark specks.
- **Labels** (`export.py`): a bead is labeled when its centre is inside the frame and its visibility is at least `labels.visibility_threshold`. Boxes are 40x40 px on the true centre, unclipped at the edge, like the real labels. Frames come in the merged-COCO layout (`rf-detr/dataset.py` selects them by the `synthetic-NAME` prefix) and the per-video YOLO layout (`data-setup/yolo_split.py` finds `synthetic-NAME_dataset/`). Per-frame metadata keeps every bead, labeled or not, with its depth, visibility and class.

## Measurements (`calibration/real-2um.yaml`)

`measure` reads raw 16-bit frames of the 9 training and 2 validation videos. It never reads the test split or the two verified videos (R18). Every value carries its method, sources and date. Headline numbers from the 2026-12-23 run (fixed bead finder):

| Quantity | Value |
|---|---|
| Background (bead-free) | 1,318-2,316 ADU (5th-95th percentile) |
| Noise sigma | 22-30 ADU, shot-noise dominated |
| Saturated pixels | median 0.4%, up to 9% in the brightest videos |
| Classes | 98% bright-centred, 0.3% faint, 1.8% dark-centred (the faint and dark detections are mostly noise and debris, so no dark-centred beads are drawn) |
| Isolated bright bead | centre +1.00, zero near 17 px, ring -0.27 near 24 px |
| Spot offset | median 1.6 px, 90th percentile 4.5 px |
| Per-frame displacement (isolated) | median 7.7 px |
| Nearest neighbour | median 1.04 diameters |
| Beads per frame (detected) | 366-2,836 (5th-95th percentile) |
| Bright centre contrast | 0.44 / 0.84 / 1.13 (25th / 50th / 75th percentile) |
| Light ring, isolated bright beads | 3.0% median, 5.6% 90th percentile (single beads, noise included); 1.5% (dark-centred) to 2.7% (bright) in the median profile |

## Pilot

Four groups train on the same real videos: the training split minus both verified videos. Each group adds one thing to the one before it:

| Group | Training data |
|---|---|
| R | original LodeSTAR labels (baseline) |
| A | R plus photometric augmentation (`pilot.augmentation`) |
| L | A plus a box for every visible, ringed bead LodeSTAR missed (see below) |
| S | L plus `pilot.synthetic_frames` synthetic frames, trained for proportionally fewer epochs |

S's extra frames would otherwise give it more optimizer steps per epoch. R and A were still improving at the 50-epoch cap, so `pilot-build` scales S's epochs and early-stopping patience by real training frames over S's training frames (540 / 1,080 gives 25 epochs, patience 5), and every group gets the same number of steps. L and S also pick their best checkpoint against validation frames carrying L's added labels; corrected validation labels are part of the label-fix treatment.

What group L corrects, measured on the verified 80% crops (`pilot-calibrate` records it): LodeSTAR misses about 11% of the reviewers' beads, almost all bright-centred beads in dense packing. Group L adds a detection only when its dark ring closes all the way round (`dark_all_around`). That keeps the boxes off the plateaus and hollows beside bright beads, debris and smudges: on the crops, 93% of the additions are real beads (164 of 176), against 73% (296 of 405) without the ring test, which still adds 55% of the real ones. The crops come from one video and 175 of the 176 additions are bright, so this doesn't show how accurate the rule is on faint or dark beads, or in the sparser training videos. Beads touching several neighbours, whose rings break, stay unlabeled. Real faint and dark-centred beads are under 2% of beads, and most label-free "faint" or "dark" detections in the training videos are debris or noise, not beads: the label-coverage check's 7% (faint) and 2% (dark) coverage reflects that, not thousands of missed beads.

1. `pilot-calibrate` tries to recover the reviewers' faint-bead rule from the verified 80% crops. In those crops every bead was labeled (the faintest at 22.6 noise sigmas), so the rule isn't identified and `labels.visibility_threshold` keeps its stand-in of 3.0.
2. `generate --run pilot --frames 540 --workers 12`, then `pilot-build --workers 12`. This writes `output/pilot/{R,A,L,S}/`, each with a merged-COCO set, a YOLO split and one complete RF-DETR config per seed. It also writes `output/pilot/L/overlays/` for a visual check of the added boxes.
3. Train each group and seed: `cd ../rf-detr && uv run python train.py --config ../synthetic-data/output/pilot/<G>/rf_detr_config_seed<k>.yaml`. Train a group's seeds one after another: `train.py` rebuilds the group's `coco/split/` at start, so parallel runs of one group would race on it.
4. Run each model on the 100% Redo recording, from `particle-tracking/`:

   ```bash
   uv run python track.py --model-type rf-detr --variant large \
     --checkpoint ../synthetic-data/output/pilot/<G>/checkpoints/seed<k>/checkpoint_best_total.pth \
     --input "<100% Redo TIFF>" --output-dir ../synthetic-data/output/pilot/<G>/track/seed<k> \
     --override ../synthetic-data/pilot_tracking.yaml
   ```

   Save the `frame, x, y` columns of each `tracks.csv` as `<G>_seed<k>.csv`, all in one folder. `pilot_tracking.yaml` sets 704 px tiles, because RF-DETR returns at most 300 beads per tile and `track.py`'s default 1,024 px tiles hold up to 547. It also keeps short tracks: the default drops them, and faint and dark beads that flicker in and out would then count as missed by the detector.
5. `pilot-score --predictions <dir> --tile-size 704` reads only `<G>_seed<k>.csv` files for groups R, A, L and S. It refuses any other CSV in the folder (such as a `tracks.csv` or a backup like `S_seed1_old.csv`) and two files for one seed, since an extra file would count as another seed. It scores against the verified centres within half a diameter, over every verified frame: a frame with no predictions counts its beads as missed (`frames_without_predictions` reports how many). It prints the report as JSON. It reports recall per appearance class, precision and F1, and the verdict. A gap counts only beyond seed spread. The go/no-go gate (`gate`, and the headline `outcome`) is the requirements' R22: S must beat A on faint + dark recall and must not lose F1 to A. `f1` and `rare_recall` each also describe the full S, L, A ordering, which shows whether a gain comes from the synthetic frames or from L's label fixes. The faint + dark sample size is reported with them. `--tile-size` must be the tile size the predictions were made with: if more than 1% of the verified beads sit in tiles holding more beads than the detector can return (`--max-detections`, 300), the scores are still reported but the verdict is "undetermined".

The first pilot (2026-12-04, commit bd15241) trained L and S without augmentation and added every visible unlabeled detection. S beat A on faint + dark recall (8.9% vs 1.3%) but lost F1 (0.838 vs 0.843): most of the extra detections were background gaps, smudges and dark dots, learned from L's false additions (#63). Groups R and A are unchanged since, so their predictions carry over.

The second pilot (2026-12-11, commit 6bd0fba) added the ring test and gave L and S group A's augmentation. On its numbers S beat A on faint + dark recall (4.5% vs 1.3%) without losing F1 (0.846 vs 0.843), but the verdict is undetermined:

- **The detector ran out of boxes.** The models ran on 1,024 px tiles, and 83% of the verified beads sit in tiles holding more than the 300 beads RF-DETR can return (up to 547). The scores mostly measure that limit. `pilot-score --tile-size 1024` now withholds the verdict. The first pilot used the same tiles. Rerun the saved models on 704 px tiles, which hold at most 274.
- **S's synthetic labels were off-centre.** In frames generated before 2026-12-22, labels sit a median 4.4 px from the visible bead, and 30% are more than 5 px off (3 frames; now 0.8 px and none). S needs new frames and retraining before synthetic data can be judged.
- **The scored faint and dark points look mostly mislabeled.** Of 32 random ones, almost none had a visible bead. Over 12 frames, `find_beads` has a bead within half a diameter of 8% of the 252 faint and dark points, against 87% of the bright ones. A point's class is measured at its labeled position, so a label on empty background counts as faint or dark. A reviewer still has to confirm this.
- **The gain over A comes from the label fix, not the synthetic frames.** L has the highest faint + dark recall (7.6%), and its F1 (0.844) ties S's. S also trained on each real frame for about half as many epochs as L.
- **The scoring video isn't fully unseen.** The ring test was added after checking the first pilot's false positives on the same 100% Redo frames.

## Sequences and the benchmark

`sequence` writes `frames/frame_*.png`, `ground_truth.json` and `ground_truth_tracks.csv` in the formats `verification/render.py` produces, plus `trajectories.csv` with every bead. `params.json` is written last, so a sequence folder without it is incomplete (a rerun clears the old ground truth before rendering). Score it with `verification/benchmark.py --frames <seq>/frames --ground-truth <seq>/ground_truth.json --ground-truth-tracks <seq>/ground_truth_tracks.csv`. Use a copy of `verification/config.yaml` with these changes, so matching is at half a bead diameter (22.2 px):

- `dataset_profile: <repo>/dataset-profiles/synthetic-brightfield-2um.yaml`;
- `benchmark.match_distance: 22.2` (detection metrics);
- `tracking.matching_threshold_radii: 5.55` (MOTA/IDF1 match at radii x `synthetic.psf_sigma` 4.0 = 22.2 px);
- for `--model-type trackpy`, remove `benchmark.trackpy.diameter` (7 px, tuned for the old renders) so it derives from the profile (27 px).

Checked end to end on a 15-frame sequence (exploratory library) with both `--tracker trackpy` and `--tracker bytetrack`.

## Known limits

- Tracked sequences don't keep `compose.class_mix`: every bead starts bright and its depth walks across `sequence.depth_um`, which reaches the grey-centred depths but not the dark-centred ones. In a 12-frame example (2026-12-23), 0.4% of beads in the last frame looked faint and none dark-centred. Before the change, faint and dark beads together were 38% of the last frame.
- Scalar imaging ((S1 + S2)/2) and a flat wavelength band; condenser NA, spectrum and camera gain are unknown (#63) and bracketed by ranges.
- Motion blur isn't rendered. Measured elongation is small (median 1.04) and only weakly tied to displacement (r = 0.25).
- Touching beads add contrast; multiple scattering between them isn't modeled.
- Realism report (2026-12-23, fixed bead finder, at the real bright and faint shares, no dark-centred beads, 3 seeds of 12 frames; old renderer 3 seeds of 4): the generator does not meet the bar. Its bead-scale spectrum differs from real frames by 0.61 ± 0.11 (0.73, 0.55 and 0.54 by seed), against 0.53 between real videos. The old renderer scores 1.19 and blurred noise with no beads 1.60. Each frame is compared with the real frame nearest in bead count, so the counts move this score: with the earlier finder, which counted empty background, the bar was 0.64 and the generator met it at 0.58. The generator of that report scores 0.56 ± 0.03 with the fixed finder and misses the bar too. Isolated-profile RMS 0.030 ± 0.006 (old renderer 0.23), spot offset median 1.6 px vs real 1.7, bright centre contrast median 0.94 vs 0.83. The spectrum score has no phase, so it can't tell beads from an image with the same spectrum; read it with the other rows.
- Bright beads vary more than real ones (centre-contrast IQR 0.85 vs 0.67) and are somewhat brighter (median 0.94 vs 0.83; 3 seeds of 12 frames, 2026-12-23). Isolated dim beads also have a darker ring than real ones (about -13% against -7%). Each real video has one focus and exposure, while every synthetic frame draws from the depths pooled over all videos.
- No dark-centred beads are drawn (decided 2026-12-23): the model makes them solid dark discs about 2.8 µm wide, and nothing like that shows in 44 real frames from the 11 training and validation videos. The real detections with a dark centre are mostly specks about 1 µm wide, probably debris (unconfirmed), and those are not drawn either. Faint, grey-centred beads can't be checked: real frames hold almost none, and their faint detections are mostly noise.
- The background is flat plus a gentle gradient. Real frames also carry slow structure (out-of-focus debris, fibres, illumination flicker) on scales above a few pixels: it raises the spread of consecutive-frame differences from 27.6 to 37.2 ADU. Camera noise itself is white (lag-1 about -0.01 with a 3 px high-pass, as for white noise).
