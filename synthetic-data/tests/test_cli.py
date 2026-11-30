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
        ["label-coverage"],
        ["pilot-calibrate"],
        ["pilot-build"],
        ["pilot-score", "--predictions", "preds"],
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
    assert main(["pilot-score", "--predictions", str(tmp_path)]) == 2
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
    monkeypatch.setattr(pilot, "score_against_verified", lambda cfg, df, name: {"f1": 0.5})
    assert main(["--config", str(path), "pilot-score", "--predictions", str(preds)]) == 0
    out = capsys.readouterr()
    report = json.loads(out.out)  # stdout is pure JSON
    assert "verdict" not in report and report["runs"]["A"][0]["f1"] == 0.5
    assert "no verdict" in out.err
    assert json.loads((tmp_path / "pilot" / "verdict.json").read_text()) == report


def test_pilot_score_refuses_a_backup_file_instead_of_counting_it_as_a_seed(tmp_path, capsys):
    (tmp_path / "S_seed1.csv").write_text("frame,x,y\n")
    (tmp_path / "S_seed1_old.csv").write_text("frame,x,y\n")
    assert main(["pilot-score", "--predictions", str(tmp_path)]) == 2
    assert "S_seed1_old.csv" in capsys.readouterr().err
