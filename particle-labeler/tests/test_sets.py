import pytest
import yaml
from conftest import do, write_png

from particle_labeler.__main__ import main
from particle_labeler.errors import SetError
from particle_labeler.session import Session
from particle_labeler.sets import Registry, open_set, problem_with


def test_config_offers_the_verified_video_and_finds_training_folders(registry):
    assert list(registry.specs) == ["verified", "Video-20-A-1"]
    spec = registry.specs["Video-20-A-1"]
    assert spec.name == "Video 20% A_1"
    assert spec.video_name == "Video 20% A_1_MMStack_Default.ome"
    assert len(open_set(spec).frames) == 4


def test_the_config_file_in_the_repo_is_valid():
    specs = Registry().specs
    assert {"verified-100", "verified-80-lower", "verified-80-top-middle"} <= set(specs)


def test_a_verified_set_can_say_which_frames_to_check(data):
    path = data / "tool" / "label_sets.yaml"
    settings = yaml.safe_load(path.read_text())
    for step in (0, "ten"):
        settings["verified"][0]["check_every"] = step
        path.write_text(yaml.safe_dump(settings))
        with pytest.raises(SetError, match="check_every"):
            Registry(path)
    settings["verified"][0]["check_every"] = 2
    path.write_text(yaml.safe_dump(settings))
    assert Session(Registry(path).specs["verified"]).overview()["check_every"] == 2


def test_missing_files_make_a_set_unavailable_and_leave_the_others(data, registry):
    (data / "verified" / "truth.csv").unlink()
    assert "truth.csv was not found" in problem_with(registry.specs["verified"])
    assert problem_with(registry.specs["Video-20-A-1"]) is None


def test_a_name_matching_two_videos_is_refused(data, registry):
    (data / "verified" / "video two.tif").write_bytes(b"")
    assert "matches 2 files" in problem_with(registry.specs["verified"])


def test_wrong_video_for_the_labels_is_refused(data, registry):
    """The real 100short.tif is a smaller, different video than its folder suggests."""
    (data / "verified" / "truth.csv").write_text("frame,x,y\n0,3199,2199\n")
    with pytest.raises(SetError, match="Is it the right video"):
        open_set(registry.specs["verified"])


def test_an_image_folder_without_labels_opens_empty(tmp_path, registry):
    write_png(tmp_path / "crops to label" / "a.png")
    spec = registry.add_path(tmp_path / "crops to label")
    answer = Session(spec).describe(0)
    assert answer["labels"] == [] and answer["error"] is None
    assert spec.kind == "folder" and spec.labels is None


def test_same_named_folders_keep_separate_corrections(tmp_path, registry):
    specs = []
    for parent in ("one", "two"):
        write_png(tmp_path / parent / "images" / "a.png")
        specs.append(registry.add_path(tmp_path / parent))
        write_png(tmp_path / parent / "same" / "a.png")
        specs.append(registry.add_path(tmp_path / parent / "same"))
    assert len({spec.corrections for spec in specs}) == 4


def test_opening_a_known_folder_or_video_gives_its_own_set(data, registry, labels_dir):
    known = registry.specs["Video-20-A-1"]
    assert registry.add_path(labels_dir.parent) is known
    assert registry.add_path(labels_dir.parent / "images") is known
    video = registry.add_path(data / "verified" / "video one.tif")
    assert video is registry.specs["verified"]


def test_a_verified_video_with_brackets_in_its_name_is_recognised(data):
    """Read as a pattern, such a name doesn't match itself."""
    (data / "verified" / "video one.tif").rename(data / "verified" / "video [1].tif")
    registry = changed(data, video="../verified/video [1].tif")
    video = registry.add_path(data / "verified" / "video [1].tif")
    assert video is registry.specs["verified"]


def changed(data, **entry):
    """The sets after a change to the verified set's entry in the config file."""
    path = data / "tool" / "label_sets.yaml"
    settings = yaml.safe_load(path.read_text())
    settings["verified"][0].update(entry)
    path.write_text(yaml.safe_dump(settings))
    return Registry(path)


def test_training_images_of_a_verified_video_are_for_testing_only(data, registry, labels_dir):
    assert registry.specs["verified"].testing_only
    assert not registry.specs["Video-20-A-1"].testing_only
    # The crops' file name says nothing about the video, which needn't be on this PC.
    registry = changed(data, cut_from="../raw/high/Video 20% A*.tif")
    assert registry.specs["Video-20-A-1"].testing_only
    write_png(data / "raw" / "high" / "video one_dataset" / "images" / "a.png")
    (data / "raw" / "high" / "video one_dataset" / "labels").mkdir()
    write_png(data / "copy" / "video one_dataset" / "images" / "a.png")
    registry = Registry(data / "tool" / "label_sets.yaml")
    assert registry.specs["video-one"].testing_only
    assert registry.add_path(data / "copy" / "video one_dataset").testing_only


def test_a_scoring_video_without_verified_labels_is_for_testing_only(data):
    path = data / "tool" / "label_sets.yaml"
    settings = {**yaml.safe_load(path.read_text()), "testing": ["Video 20% A_1_*"]}
    path.write_text(yaml.safe_dump(settings))
    write_png(data / "raw" / "Video 20% A_10_MMStack_Default.ome_dataset" / "images" / "a.png")
    (data / "raw" / "Video 20% A_10_MMStack_Default.ome_dataset" / "labels").mkdir()
    specs = Registry(path).specs
    assert specs["Video-20-A-1"].testing_only and not specs["Video-20-A-10"].testing_only


def test_the_scoring_videos_of_the_repo_are_kept_out_of_training():
    video = "5 ul Au Citrate + 2.5 ul 1% of 2ul + 2.5 ul pf NaCl Trial 1 40% Light Intensity"
    registry = Registry()
    assert registry._for_testing(f"{video}_1_MMStack_Default.ome")
    assert not registry._for_testing(f"{video}_2_MMStack_Default.ome")


def test_two_sets_with_one_name_are_refused_with_both_folders(data, labels_dir):
    copy = data / "raw" / "low" / labels_dir.parent.name
    (copy / "images").mkdir(parents=True)
    (copy / "labels").mkdir()
    with pytest.raises(SetError, match="high.* and .*low"):
        Registry(data / "tool" / "label_sets.yaml")


def test_corrections_of_a_set_that_is_gone_are_named(data, registry, training, labels_dir, capsys):
    assert registry.unused_corrections() == []
    do(training, 0, "delete", ids=[0])
    assert registry.unused_corrections() == []
    labels_dir.rename(labels_dir.parent / "old labels")
    config = data / "tool" / "label_sets.yaml"
    assert Registry(config).unused_corrections() == [training.spec.corrections]
    assert main(["--config", str(config), "sets"]) == 0
    assert "Video-20-A-1 holds corrections" in capsys.readouterr().err


def test_a_lone_video_opens_without_labels(data, registry):
    (data / "verified" / "video one.tif").rename(data / "other [1].tif")
    assert len(open_set(registry.add_path(data / "other [1].tif")).frames) == 3


@pytest.mark.parametrize(
    "change",
    [{"box_size_px": 0}, {"corrections_dir": None}, {"verified": [{"id": "a b"}]}]
    + [{"testing": "Video 20%"}, {"testing": [20]}],
)
def test_a_bad_config_is_refused_by_name(data, change):
    path = data / "tool" / "label_sets.yaml"
    path.write_text(yaml.safe_dump({**yaml.safe_load(path.read_text()), **change}))
    with pytest.raises(SetError):
        Registry(path)


def test_a_missing_training_folder_is_listed_with_its_full_path(data):
    (data / "raw").rename(data / "moved")
    registry = Registry(data / "tool" / "label_sets.yaml")
    assert list(registry.specs) == ["verified", "raw"]
    assert str(data / "raw") in problem_with(registry.specs["raw"])
