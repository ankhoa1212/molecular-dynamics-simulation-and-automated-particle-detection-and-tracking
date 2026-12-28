# synthetic-data

Generates labeled synthetic brightfield frames of 2 µm polystyrene beads for training RF-DETR and YOLOv12, at the real microscope's pixel scale (0.045 µm/px) and frame size (3200x2200). It also measures the real videos it imitates, writes tracked sequences for `verification/benchmark.py`, and runs the pilot that decides whether synthetic frames help. Tracked in issue #63.

The goal is more and more varied training data, so detectors recognize beads even when they look unusual. Exact realism is not the goal: the realism report is a check that catches rendering mistakes (such as light rings real beads don't have), and whether the frames are good enough is decided by how detectors trained on them do on real videos. Today's settings still copy the typical real bead, so frames vary less than that goal calls for (see [Known limits](#known-limits)).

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
| 5. Check for rendering mistakes | `realism-report --old-renderer-dump output/lammps/scene_phi0.40_seed1.lammpstrj` | `output/realism/` | ~10 min |
| 6. Tracked sequences | `sequence --run NAME --frames N` | `output/sequences/NAME/` | ~5 s/frame |
| 7. Pilot | `pilot-build`, `pilot-score` | `output/pilot/` | see below |

`check-config` validates `config.yaml` and prints it. Input problems (a bad config, a missing input, a refused video) exit with status 2 and a one-line message. Rerunning `generate` with the same run name resumes it; `output/synthetic/<run>/run.json` fingerprints the config, library, calibration targets and LAMMPS scenes, and a run made from different inputs (or asked for fewer frames than it holds) is refused rather than mixed. The fingerprint doesn't cover the code, so use a new run name after changing the generator. After a new library or measurement, `fit-appearance` (~20 s) ranks `optics.aberration_blur_px` and `compose.condenser_na` choices against the real beads; frames fit their bright-bead depth and illumination-offset mix automatically.

## How it works

- **Bead appearance** (`library.py`, `mie.py`): exact Mie scattering of a 1 µm-radius polystyrene sphere (n 1.59) in water, imaged by the NA 1.45 objective. Light scattered into water reaches the objective only up to NA 1.33, computed at 0.98 x 1.33. Images are averaged over the condenser aperture (a disk of illumination directions) and a 0.50-0.65 µm band. A 5 px Gaussian blur stands in for the aberration of imaging water through an oil objective. That gives the soft core and shallow ring of the real beads. The model also puts a light ring outside every bead, 3-6% of background around bright-centred beads and 14-29% around dark-centred ones, at every depth and condenser NA; real bright-centred beads show about 2%. So the light beyond a bead's edge is compressed to the typical real height for its brightness (calibration `light_ring`), falling to none for grey-centred beads, which are too dim to measure. This is an empirical correction, not optics; the bead and its dark ring are untouched. Moving the disk's centre off axis shifts the bright spot, as in the real videos. It also moves a defocused bead's whole image sideways, by up to 10 px, so each image is recentred on its dark ring before use: a bead's label sits where the bead is seen, as in the real labels. The library holds images over depth (-2.5 to 4.0 µm), condenser NA (0.25-0.7) and illumination offset (0-0.2 NA), so frames need no Mie solve. `fit-appearance` ranks blur and condenser NA by how well the fitted bead mix (below) reproduces the real bright beads; frames use a 5 px blur at NA 0.32 and 0.4.
- **Scenes** (`geometry.py`, `lammps_runs.py`, `lammps/scene.in`): bead positions come from dedicated overdamped-Brownian LAMMPS runs in a periodic box larger than the 72x50 bead-diameter frame. Area fractions run from 0.1 to 0.6 (about 450-2,700 beads per frame; real frames hold 236-2,835 located beads, and trackpy undercounts dense packing). At 2 kT attraction the beads form touching branched clusters with voids, as in the real videos; above about 0.7 they would crystallize, which real frames never show. Positions can also come from random sequential addition. One length unit is one bead diameter, so the single pixel-scale value sets both bead size and spacing.
- **Composition** (`compose.py`): per frame, a condenser NA, illumination offset and direction, background level and gentle gradient are drawn. Per bead, an appearance class is drawn (bright or faint by default, by `compose.class_mix`), then a depth that gives that class. A bright bead's spot shift, brightness and outer fringe depend strongly on its depth, and real beads sediment, so bright depths and the frame's offset are not uniform: `fit_bright_mix` fits their weights so that, pooled over frames, the spot offset and centre contrast distributions and the isolated bead's mean radial profile match the real ones in the calibration file. Depths whose light ring is stronger than `compose.max_light_ring` (6% of background; single real beads' 90th-95th percentile is 5.3-6.6%) are never used: between 0 and +0.3 µm the optics give a dim centre inside a light ring of 8-19%, which real dim beads lack. Dim beads come mostly from +3 to +4 µm instead. Faint and dark depths are uniform, as real beads that dim aren't measured. `class_mix` sets the shares beads are drawn at. In dense scenes neighbours' light changes how a faint bead looks, so `generate` also prints the shares measured in the finished frames. Bead contrasts add up, then Poisson-like shot noise and read noise are applied in 12-bit units, the 4095 ceiling clips, and each frame is min-max stretched to 8 bits as `data-setup/extract_frames.py` does for the real frames.
- **One appearance rule** (`appearance.py`): centre contrast, visibility (peak contrast over noise) and class (sign of the centre contrast, or faint) are computed the same way for real, synthetic and scored beads, at positions that are already known.
- **Locating real beads** (`locate_beads`): measuring how real beads look needs their positions, and for that only, plain trackpy runs on the background-normalized contrast and keeps spots whose centre is at least 10% above the local background (`appearance.locate_min_contrast`). Empty background beside beads sits 2-10% above it, because the beads' dark rings pull the local background down. This is not a detector: finding beads is YOLO's and RF-DETR's job, and it never makes or corrects a training label. It misses beads dimmer than the cut, and in dense, dim frames it also picks up some gaps between beads.
- **Labels** (`export.py`): a bead is labeled when its centre is inside the frame and its visibility is at least `labels.visibility_threshold`. Boxes are 40x40 px on the true centre, unclipped at the edge, like the real labels. Frames come in the merged-COCO layout (`rf-detr/dataset.py` selects them by the `synthetic-NAME` prefix) and the per-video YOLO layout (`data-setup/yolo_split.py` finds `synthetic-NAME_dataset/`). Per-frame metadata keeps every bead, labeled or not, with its depth, visibility and class.

## Measurements (`calibration/real-2um.yaml`)

`measure` reads raw 16-bit frames of the 9 training and 2 validation videos. It never reads the test split or the two verified videos (R18). Every value carries its method, sources and date. Headline numbers from the 2026-12-25 run. Bead rows cover located beads only, those with a centre at least 10% above the background:

| Quantity | Value |
|---|---|
| Background (bead-free) | 1,258-2,313 ADU (5th-95th percentile) |
| Noise sigma | 22-30 ADU, shot-noise dominated |
| Saturated pixels | median 0.4%, up to 9% in the brightest videos |
| Isolated bright bead | centre +1.00, zero near 17 px, ring -0.27 near 24 px |
| Spot offset | median 1.6 px, 90th percentile 4.5 px |
| Per-frame displacement (isolated) | median 7.2 px |
| Nearest neighbour | median 1.05 diameters |
| Beads per frame (located) | 236-2,835 (5th-95th percentile) |
| Centre contrast | 0.45 / 0.85 / 1.13 (25th / 50th / 75th percentile) |
| Light ring, isolated beads | 2.9% median, 5.3% 90th percentile (single beads, noise included); 1.5% (dimmest) to 2.5% (brightest) in the median profile |

## Pilot

Three groups train on the same real videos, the training split minus both verified videos, with the same LodeSTAR labels. Each group adds one thing to the one before it:

| Group | Training data |
|---|---|
| R | the real frames (baseline) |
| A | R plus photometric augmentation (`pilot.augmentation`) |
| S | A plus `pilot.synthetic_frames` synthetic frames, trained for proportionally fewer epochs |

S's extra frames would otherwise give it more optimizer steps per epoch. R and A were still improving at the 50-epoch cap, so `pilot-build` scales S's epochs and early-stopping patience by real training frames over S's training frames (540 / 1,080 gives 25 epochs, patience 5), and every group gets the same number of steps.

1. `generate --run pilot --frames 540 --workers 12`, then `pilot-build`. This writes `output/pilot/{R,A,S}/`, each with a merged-COCO set, a YOLO split and one complete RF-DETR config per seed.
2. Train each group and seed: `cd ../rf-detr && uv run python train.py --config ../synthetic-data/output/pilot/<G>/rf_detr_config_seed<k>.yaml`. Train a group's seeds one after another: `train.py` rebuilds the group's `coco/split/` at start, so parallel runs of one group would race on it.
3. Run each model on the 100% Redo recording, from `particle-tracking/`:

   ```bash
   uv run python track.py --model-type rf-detr --variant large \
     --checkpoint ../synthetic-data/output/pilot/<G>/checkpoints/seed<k>/checkpoint_best_total.pth \
     --input "<100% Redo TIFF>" --output-dir ../synthetic-data/output/pilot/<G>/track/seed<k> \
     --override ../synthetic-data/pilot_tracking.yaml
   ```

   Save the `frame, x, y` columns of each `tracks.csv` as `<G>_seed<k>.csv`, all in one folder. `pilot_tracking.yaml` sets 704 px tiles, because RF-DETR returns at most 300 beads per tile and `track.py`'s default 1,024 px tiles hold up to 547. It also keeps short tracks: the default drops them, and faint and dark beads that flicker in and out would then count as missed by the detector.
4. `pilot-score --predictions <dir> --tile-size 704` reads only `<G>_seed<k>.csv` files for groups R, A and S. It refuses any other CSV in the folder (such as a `tracks.csv` or a backup like `S_seed1_old.csv`) and two files for one seed, since an extra file would count as another seed. It scores against the verified centres within half a diameter, over every verified frame: a frame with no predictions counts its beads as missed (`frames_without_predictions` reports how many). It prints the report as JSON and saves it as `verdict.json` in that folder. It reports recall per appearance class, precision and F1, and the verdict. A gap counts only beyond seed spread. The go/no-go gate (`gate`, and the headline `outcome`) is the requirements' R22: S must beat A on faint + dark recall and must not lose F1 to A. `f1` and `rare_recall` each also say how S compares with A on that score. The faint + dark sample size is reported with them. `--tile-size` must be the tile size the predictions were made with: if more than 1% of the verified beads sit in tiles holding more beads than the detector can return (`--max-detections`, 300), the scores are still reported but the verdict is "undetermined".

Two earlier pilots (2026-12-04, commit bd15241, and 2026-12-11, commit 6bd0fba) had a fourth group, L, which added boxes where a custom bead finder saw a bead that LodeSTAR had missed. S was built on L's labels. The finder and group L were removed on 2026-12-25: by eye, about a quarter of the added boxes sampled from the six sparse training videos were beads, and L's F1 tied A's in the second pilot (0.844 vs 0.843). Neither pilot says whether synthetic frames help:

- **S differed from A in two ways**, L's labels and the synthetic frames. S now differs from A only by its synthetic frames. `pilot-score` refuses `L_seed<k>.csv` files; the old S predictions shouldn't be scored against A either.
- **The detector ran out of boxes.** The models ran on 1,024 px tiles, and 83% of the verified beads sit in tiles holding more than the 300 beads RF-DETR can return (up to 547). The scores mostly measure that limit, and `pilot-score --tile-size 1024` withholds the verdict. 704 px tiles hold at most 274. Groups R and A are unchanged since, so their trained models carry over; their saved predictions don't.
- **S's synthetic labels were off-centre.** In frames generated before 2026-12-22, labels sit a median 4.4 px from the visible bead, and 30% are more than 5 px off (3 frames; now 0.8 px and none). S needs new frames and retraining.
- **The scored faint and dark points look mostly mislabeled.** Of 32 random ones, almost none had a visible bead. A point's class is measured at its labeled position, so a label on empty background counts as faint or dark. A reviewer still has to confirm this.

## Sequences and the benchmark

`sequence` writes `frames/frame_*.png`, `ground_truth.json` and `ground_truth_tracks.csv` in the formats `verification/render.py` produces, plus `trajectories.csv` with every bead. `params.json` is written last, so a sequence folder without it is incomplete (a rerun clears the old ground truth before rendering). Score it with `verification/benchmark.py --frames <seq>/frames --ground-truth <seq>/ground_truth.json --ground-truth-tracks <seq>/ground_truth_tracks.csv`. Use a copy of `verification/config.yaml` with these changes, so matching is at half a bead diameter (22.2 px):

- `dataset_profile: <repo>/dataset-profiles/synthetic-brightfield-2um.yaml`;
- `benchmark.match_distance: 22.2` (detection metrics);
- `tracking.matching_threshold_radii: 5.55` (MOTA/IDF1 match at radii x `synthetic.psf_sigma` 4.0 = 22.2 px);
- for `--model-type trackpy`, remove `benchmark.trackpy.diameter` (7 px, tuned for the old renders) so it derives from the profile (27 px).

Checked end to end on a 15-frame sequence (exploratory library) with both `--tracker trackpy` and `--tracker bytetrack`.

## Known limits

- Frames vary less than the goal calls for. Bright beads' depths and the illumination offset are fitted to the real distributions, blur and camera noise are fixed, only two condenser NAs are used, and 99.7% of beads are drawn bright. Crowding does vary widely (area fraction 0.03-0.6).
- Tracked sequences don't keep `compose.class_mix`: every bead starts bright and its depth walks across `sequence.depth_um`, which reaches the grey-centred depths but not the dark-centred ones. In a 12-frame example (2026-12-23), 0.4% of beads in the last frame looked faint and none dark-centred. Before the change, faint and dark beads together were 38% of the last frame.
- Scalar imaging ((S1 + S2)/2) and a flat wavelength band; condenser NA, spectrum and camera gain are unknown (#63) and bracketed by ranges.
- Motion blur isn't rendered. Measured elongation is small (median 1.04) and only weakly tied to displacement (r = 0.20).
- Touching beads add contrast; multiple scattering between them isn't modeled.
- Realism report (2026-12-25, beads located with plain trackpy, 3 seeds of 12 frames; old renderer 3 seeds of 4): the generator's bead-scale spectrum differs from real frames by 0.57 ± 0.07 (0.65, 0.52 and 0.53 by seed), so it misses the report's bar, the 0.43 between real videos. That is a reference point, not a condition for using the frames. The old renderer scores 1.19 and blurred noise with no beads 1.60. Each frame is compared with the real frame nearest in bead count, so how beads are located moves the bar: with two versions of an earlier custom bead finder it was 0.64 and 0.53. Compare scores only within one report. Isolated-profile RMS 0.035 ± 0.013 (old renderer 0.27), spot offset median 2.0 ± 0.4 px vs real 1.7. The spectrum score has no phase, so it can't tell beads from an image with the same spectrum; read it with the other rows.
- Beads are brighter than real ones (centre contrast median 1.06 vs 0.84), with about the same spread (IQR 0.62 vs 0.65; 3 seeds of 12 frames, 2026-12-25). Isolated dim beads also have a darker ring than real ones (about -13% against -7%, 2026-12-23). Each real video has one focus and exposure, while every synthetic frame draws from the depths pooled over all videos.
- Real beads dimmer than 10% centre contrast aren't located, so nothing here measures them: not their share, their light ring or their count. Some real videos hold many (dim grey beads in the higher-salt recordings), and LodeSTAR's labels miss many of them too.
- No dark-centred beads are drawn (decided 2026-12-23): the model makes them solid dark discs about 2.8 µm wide, and nothing like that shows in 44 real frames from the 11 training and validation videos. Dark spots in the real frames are mostly specks about 1 µm wide, probably debris (unconfirmed), and those are not drawn either. The share of faint, grey-centred beads (`compose.class_mix`) is a stand-in.
- The background is flat plus a gentle gradient. Real frames also carry slow structure (out-of-focus debris, fibres, illumination flicker) on scales above a few pixels: it raises the spread of consecutive-frame differences from 27.6 to 37.2 ADU. Camera noise itself is white (lag-1 about -0.01 with a 3 px high-pass, as for white noise).
