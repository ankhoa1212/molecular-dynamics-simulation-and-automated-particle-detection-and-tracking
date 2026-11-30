import json

import pytest
import yaml

from synthetic_data.cli import build_parser, main
from synthetic_data.config import DEFAULT_CONFIG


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
