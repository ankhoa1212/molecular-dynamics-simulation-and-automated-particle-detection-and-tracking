import json

import pytest
import yaml

from synthetic_data.cli import build_parser, main
from synthetic_data.config import DEFAULT_CONFIG, ConfigError
from synthetic_data.realdata import ExcludedVideoError


@pytest.mark.parametrize(
    "argv",
    [
        ["check-config"],
        ["lammps-scenes", "--ranks", "2"],
        ["build-library"],
        ["generate", "--run", "r", "--frames", "3"],
        ["sequence", "--run", "r", "--frames", "3"],
        ["fit-appearance", "--blurs", "4", "5"],
        ["realism-report"],
        ["pilot-build"],
        ["pilot-score", "--predictions", "preds", "--tile-size", "704"],
        ["measure"],
    ],
)
def test_every_command_parses_without_prompts(argv):
    args = build_parser().parse_args(argv)
    assert callable(args.func)


def test_check_config_prints_the_config_as_json(capsys):
    assert main(["check-config"]) == 0
    cfg = json.loads(capsys.readouterr().out)
    assert cfg["scale"]["pixel_um"] == 0.045


def test_input_errors_exit_2_with_one_line_instead_of_a_traceback(tmp_path, capsys):
    broken = yaml.safe_load(DEFAULT_CONFIG.read_text())
    del broken["scale"]
    path = tmp_path / "broken.yaml"
    path.write_text(yaml.safe_dump(broken))
    assert main(["--config", str(path), "check-config"]) == 2
    err = capsys.readouterr().err
    assert err.startswith("error: ") and "scale.pixel_um" in err and "Traceback" not in err


def test_pilot_score_refuses_an_empty_predictions_directory(tmp_path, capsys):
    assert main(["pilot-score", "--predictions", str(tmp_path), "--tile-size", "704"]) == 2
    assert "prediction files" in capsys.readouterr().err


def test_every_help_text_formats():
    # A bare "%" in a help string breaks --help (and, on Python 3.14+, building the parser).
    parser = build_parser()
    parser.format_help()
    subparsers = next(a for a in parser._actions if a.choices and isinstance(a.choices, dict))
    for name, sub in subparsers.choices.items():
        assert sub.format_help(), name


@pytest.mark.parametrize(
    "error",
    [
        ConfigError("bad value"),
        ExcludedVideoError("refused video"),
        FileNotFoundError("no such input"),
    ],
)
def test_every_input_error_type_exits_2_with_one_line(error, monkeypatch, capsys):
    from synthetic_data import cli

    def fail(args):
        raise error

    monkeypatch.setattr(cli, "_cmd_check_config", fail)
    assert main(["check-config"]) == 2
    err = capsys.readouterr().err
    assert err.startswith("error: ") and str(error) in err and err.count("\n") == 1


def test_pilot_score_without_all_groups_prints_json_and_no_verdict(tmp_path, monkeypatch, capsys):
    from synthetic_data import pilot

    config = yaml.safe_load(DEFAULT_CONFIG.read_text())
    config["pilot"]["output_dir"] = str(tmp_path / "pilot")
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    preds = tmp_path / "preds"
    preds.mkdir()
    (preds / "A_seed1.csv").write_text("frame,x,y\n0,1.0,2.0\n")
    monkeypatch.setattr(pilot, "score_against_verified", lambda cfg, df, name, log: {"f1": 0.5})
    monkeypatch.setattr(pilot, "verified_tile_load", lambda cfg, *tiles, log: {"tiles": tiles})
    argv = ["pilot-score", "--predictions", str(preds), "--tile-size", "704"]
    assert main(["--config", str(path), *argv]) == 0
    out = capsys.readouterr()
    report = json.loads(out.out)  # stdout is pure JSON
    assert "verdict" not in report and report["runs"]["A"][0]["f1"] == 0.5
    assert report["tiles"] == {"tiles": [704, 100, 300]}
    assert report["predictions"] == str(preds)
    assert "no verdict" in out.err
    assert json.loads((preds / "verdict.json").read_text()) == report


def test_pilot_score_refuses_a_backup_file_instead_of_counting_it_as_a_seed(tmp_path, capsys):
    (tmp_path / "S_seed1.csv").write_text("frame,x,y\n")
    (tmp_path / "S_seed1_old.csv").write_text("frame,x,y\n")
    assert main(["pilot-score", "--predictions", str(tmp_path), "--tile-size", "704"]) == 2
    assert "S_seed1_old.csv" in capsys.readouterr().err


def test_pilot_score_needs_the_tile_size_the_predictions_used(tmp_path, capsys):
    with pytest.raises(SystemExit) as error:
        main(["pilot-score", "--predictions", str(tmp_path)])
    assert error.value.code == 2 and "--tile-size" in capsys.readouterr().err


def _config_at(tmp_path):
    config = yaml.safe_load(DEFAULT_CONFIG.read_text())
    config["pilot"]["output_dir"] = str(tmp_path / "pilot")
    config["measure"]["calibration_file"] = str(tmp_path / "calibration.yaml")
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


def test_pilot_score_keeps_progress_off_stdout(tmp_path, monkeypatch, capsys):
    # Progress from the library calls (e.g. verified_truth classifying frames on a cold
    # cache) must go to stderr, or the JSON on stdout doesn't parse.
    from synthetic_data import pilot

    def chatty(result):
        def call(*args, log=print, **kwargs):
            log("  progress line")
            return result

        return call

    config = _config_at(tmp_path)
    preds = tmp_path / "preds"
    preds.mkdir()
    (preds / "A_seed1.csv").write_text("frame,x,y\n0,1.0,2.0\n")
    monkeypatch.setattr(pilot, "score_against_verified", chatty({"f1": 0.5}))
    monkeypatch.setattr(pilot, "verified_tile_load", chatty({"capped_share": 0.0}))
    argv = ["pilot-score", "--predictions", str(preds), "--tile-size", "704"]
    assert main(["--config", str(config), *argv]) == 0
    out = capsys.readouterr()
    json.loads(out.out)  # stdout is JSON only
    assert "progress line" in out.err


def test_pilot_build_prints_its_counts_and_skips_s_on_request(tmp_path, monkeypatch, capsys):
    from synthetic_data import pilot

    runs = []
    monkeypatch.setattr(pilot, "build_groups", lambda cfg, run: runs.append(run) or {"R": 1})
    config = str(_config_at(tmp_path))
    for argv in (["pilot-build"], ["pilot-build", "--no-synthetic"]):
        assert main(["--config", config, *argv]) == 0
        assert json.loads(capsys.readouterr().out) == {"R": 1}
    assert runs == ["pilot", None]


def test_pilot_score_with_all_groups_saves_the_verdict(tmp_path, monkeypatch, capsys):
    from synthetic_data import pilot

    preds = tmp_path / "preds"
    preds.mkdir()
    for group in ("A", "S"):
        (preds / f"{group}_seed1.csv").write_text("frame,x,y\n0,1.0,2.0\n")
    seen = {}

    def verdict(results, tiles):
        seen.update(groups=sorted(results), tiles=tiles)
        return {"outcome": "decided"}

    monkeypatch.setattr(pilot, "score_against_verified", lambda *a, **k: {"f1": 0.5})
    monkeypatch.setattr(pilot, "verified_tile_load", lambda *a, **k: {"capped_share": 0.0})
    monkeypatch.setattr(pilot, "verdict", verdict)
    argv = ["pilot-score", "--predictions", str(preds), "--tile-size", "704"]
    assert main(["--config", str(_config_at(tmp_path)), *argv]) == 0
    assert seen == {"groups": ["A", "S"], "tiles": {"capped_share": 0.0}}
    assert json.loads(capsys.readouterr().out)["verdict"] == {"outcome": "decided"}
    assert json.loads((preds / "verdict.json").read_text())["verdict"] == {"outcome": "decided"}


def test_pilot_score_checks_the_tile_options_before_scoring(tmp_path, monkeypatch, capsys):
    from synthetic_data import pilot

    (tmp_path / "A_seed1.csv").write_text("frame,x,y\n0,1.0,2.0\n")
    truth = pilot.pd.DataFrame({"frame": [0], "x": [1.0], "y": [2.0]})
    scored = []
    monkeypatch.setattr(pilot, "verified_truth", lambda cfg, log: truth)
    monkeypatch.setattr(pilot, "score_against_verified", lambda *a, **k: scored.append(1))
    argv = ["pilot-score", "--predictions", str(tmp_path), "--tile-size", "704"]
    assert main([*argv, "--tile-overlap", "704"]) == 2
    assert "overlap" in capsys.readouterr().err and not scored
