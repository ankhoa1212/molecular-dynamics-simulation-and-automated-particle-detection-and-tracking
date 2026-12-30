# particle-labeler

Label particles, correct existing labels and cut LodeSTAR training crops, in the browser. Everything runs on your PC and nothing is uploaded. Other accounts on the same PC can reach the tool while it is open, so don't use it on a shared server.

## Set up

You need `git` and [uv](https://docs.astral.sh/uv/getting-started/installation/). uv gets Python and the rest by itself, and no GPU is needed. On Windows, do all of this inside [WSL](https://learn.microsoft.com/windows/wsl/install), where your `D:` drive is `/mnt/d`.

```bash
git clone https://github.com/ankhoa1212/molecular-dynamics-simulation-and-automated-particle-detection-and-tracking.git
cd molecular-dynamics-simulation-and-automated-particle-detection-and-tracking
ln -s "/path/to/your/data" data      # the folder that holds the videos and labels
./run.sh particle-labeler sets       # lists what the tool finds there
```

The videos and labels are not in git. [Using it on another PC](#using-it-on-another-pc) lists what to copy. To label your own pictures you don't need the `data` link, only the last command below.

## Open it

From the repo root:

```bash
./run.sh particle-labeler                     # choose from the label sets
./run.sh particle-labeler open path/to/images # open a folder of images, or one TIFF video
```

The first run installs a small environment. The address is printed, and your browser should open by itself. Press Ctrl+C in the terminal to close the tool.

## What to label

Label a particle if you can see its own round shape and place its center:

| What you see | Do this |
|---|---|
| A round grey or bright disc, with or without a dark border | Label it. A sharp particle is a flat grey disc, about as dark as the background. |
| A soft, bright blob with a clear middle | Label it. |
| A grey patch between particles | Leave it out if its sides curve inwards, following the neighbours. |
| A grey particle in front of a bright one | Decide on each by itself. Label the grey one. Label the bright one too if you can see at least half of its round outline, with the dot at the middle of its whole circle. If it is only a bright spot, mark it as unsure. |
| A particle cut off by the edge of the picture | Label it if its center is inside the picture, so about half of it shows. Put the dot where the middle of the whole circle would be. |
| A haze, or two particles blended into one, without a center you can place | Label your best guess and mark it as unsure. |
| Only a ring, a smudge or a dark spot | Leave it out. |

Frames open as the original picture, scaled from the darkest to the brightest pixel like the training images. Judge from that, because a stronger contrast makes a faint smudge look like a particle. Press `O` to switch to a stronger contrast and back.

A label is a dot at the particle's center. A new one takes the set's default size, 40 px for the 2 µm data, unless you give it its own size or draw a box.

Automatic labels are often several pixels off. Press `A`, or **Center all labels**, to move every label in the frame to the center of its particle, or only the selected ones if there are any. Labels that are close to another one, doubtful, marked as unsure, at the edge or without a clear center stay where they are, so this helps most in sparse frames. One undo takes it all back. Mouse actions and shortcuts are under **Help** in the tool.

To mark a particle as unsure, select it and press `3`.

## Check a video

You don't have to go through every frame. The slider marks the frames to check with taller lines, and **Next to do** (`N`) stops only there. Change which ones under **Check**. The page remembers your choice in this browser.

In each frame:

1. Judge the ringed particles with `1` particle, `2` not a particle, `3` unsure. Go through them with `]`, or click one in Select. "Not a particle" deletes the label.
2. Look for particles without a label and add them. The tool can't find those for you.
3. Mark the frame as done (`M`).

A particle is ringed as doubtful if its center is hardly brighter than the background, compared with a typical particle in the same frame (`FAINT` in `particle_labeler/doubt.py`). The tool measures that in the picture itself and runs no detector. It also rings some real particles, because a sharp one is as grey as the background. It can miss a wrong label that is bright, such as one beside a particle.

## Where your work goes

Original labels, images and videos are only read. Every edit is saved at once to `data/label-corrections/<set>/`, one file per edited frame. That folder is not in git, so **back it up**.

| Folder | Holds |
|---|---|
| `frames/` | The corrected labels, done marks and judgements |
| `backups/` | Corrections you replaced with "Start again from the source" |
| `crops/` | LodeSTAR training crops cut from a video. Crops from an image folder go to `crops/` beside its images, where `train_lodestar.py` looks. |

If a frame's image or labels can't be read in full, it opens with the reason and can't be edited. If its source labels or its picture change after you corrected it, the tool asks which to keep. Undo reaches back to when the tool was started.

## Using it on another PC

Follow [Set up](#set-up) there, and copy these from your data folder. Keep the folder and file names, because the tool finds everything by name.

| Copy | When |
|---|---|
| `label-corrections/` | Always. This is your work, and only a few MB. |
| `2um-human-verified/` | For the human-verified videos. About 0.6 GB. |
| The 100% light `.tif` in `2um-automatic-particle-detection-lodestar-data/2 um Higher Concentration/` | For the human-verified 100% video. 4.2 GB. |
| Folders ending in `_dataset` in `2um-automatic-particle-detection-lodestar-data/` | For the auto-labelled videos, about 0.25 GB each. Take only those you will work on. |

The other videos (`.tif`) there aren't needed, because the auto-labelled sets open the pictures in their `_dataset` folder.

To move between your own PCs, close the tool, copy `label-corrections/` last, and work on one PC at a time. Bring the folder back the same way. If both have changed since, follow "To collect it" below instead of replacing the folder.

The start page shows which folder the tool is looking in. That is wherever the `data` link leads. A set whose files aren't there is listed with the path that was tried. To label something that isn't in the data folder, open it directly with `./run.sh particle-labeler open path/to/images`, or keep your own copy of `label_sets.yaml` and pass it with `./run.sh particle-labeler --config my_sets.yaml open`.

Corrections of something opened directly belong to that exact folder on that PC. If you move the folder, or someone else opens their own copy, the tool doesn't connect them. For work that several people share, add the video to `label_sets.yaml` instead. The start page lists corrections that belong to no set.

## Labelling with other people

Everyone labels on their own PC, and one person collects the results. Agree first on who does which videos or frames.

**To start**, each person needs the repo and the files listed under [Using it on another PC](#using-it-on-another-pc). Send the files with any file host, including your `label-corrections` folder, because it holds the corrections made so far.

**To hand in work**, a person closes the tool and sends their `data/label-corrections` folder back.

**To collect it**, close the tool, back up your own `data/label-corrections`, and run these from the repo root:

```bash
theirs="/path/to/their/label-corrections"
diff -rq "$theirs" data/label-corrections | grep ' differ$'   # frames that you both have, but not the same
cp -rnv "$theirs/." data/label-corrections/                   # adds the rest, never overwrites
```

The first command prints nothing if no frame clashes. It also lists a frame that only they continued after you sent it. Your version of a listed frame stays. To take theirs, copy that one file over yours. Some systems print a warning about `-n`, which is harmless.

**Different pictures.** Sets are matched by file name, so someone could have a cropped or different video under the same name. Each corrected frame therefore remembers the picture it was made on. When you open a set, the tool checks up to three corrected frames and warns you before you can edit. Every other frame is checked when you open or export it. Corrected frames that your copy doesn't have are named on the page and stop an export. Files that hold exactly the same pixels never cause a warning. Frames corrected before 2026-12-29 have only their size checked until their next edit.

Don't let two people use one folder at the same time, for example through Dropbox. The tool doesn't show the second copy that Dropbox makes when both change the same frame.

## Label sets

`label_sets.yaml` pairs each video or image folder with its labels. Every `<video>_dataset` folder below the listed training folders is found by itself.

Verified videos are for testing detectors, so the tool never exports them for training. That includes the auto-labelled frames of the same video, which are recognised by the video's name. If a verified file was cut from another video, name that video in the set's `cut_from`. Videos that are for testing but have no human-verified labels yet go under `testing`, such as the first 40% video of the lower concentration. The export prints which sets it left out. `rf-detr/config.yaml` still lists that video and the 80% and 100% higher-concentration videos for training, which only matters if you train on the original files.

`check_every: 10` on a verified set offers every 10th frame to check. All three have it, because detectors are scored on those frames. Without it, the tool picks a round step that gives at most 30 frames.

## Export

```bash
./run.sh particle-labeler sets                            # list the set ids
./run.sh particle-labeler export training path/to/new-dir # all training sets but the videos for testing
./run.sh particle-labeler export csv path/to/new-dir      # all verified sets, corrected
```

Add set ids or folders to export only those. The export goes to a new folder and prints what went in.

- **training** writes `<video>_dataset/images` and `labels`. It then prints the two commands that turn them into a YOLO set and an RF-DETR set with the same labels. Nothing used for training changes until you point a config at the new folders.
- **csv** keeps the verified file's columns. A `judgement` column marks the particles you were unsure about. Human-verified sets can only be exported this way.

All saved edits are exported, done or not. Frames that never had a label file are left out until you mark them as done, because an unfinished frame has missing particles.

## Tests

```bash
uv run playwright install chromium --only-shell   # once
uv run pytest tests/ -v
```
