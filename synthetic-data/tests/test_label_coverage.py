import numpy as np
import pandas as pd

from synthetic_data.appearance import AppearanceRule
from synthetic_data.config import load_config
from synthetic_data.label_coverage import coverage_for_frame, markdown_table, summarize

from beads import bright, dark, frame


def test_coverage_counts_labeled_beads_and_stray_labels():
    rule = AppearanceRule.from_config(load_config())
    centres = [(80.0, 80.0), (250.0, 80.0), (160.0, 220.0)]
    image = frame((300, 340), [bright(centres[0]), bright(centres[1]), dark(centres[2])], seed=1)
    labels = np.array([[81.0, 79.0], [249.0, 82.0], [320.0, 280.0]])  # third label: no bead
    table, stray = coverage_for_frame(image, labels, rule, radius=22.2)
    assert len(table) == 3
    assert stray == 1
    unlabeled = table[~table["labeled"]]
    assert len(unlabeled) == 1 and unlabeled.iloc[0]["cls"] == "dark"
    summary = summarize(table, stray).set_index("class")
    assert summary.loc["all", "coverage"] == round(2 / 3, 4)
    assert summary.loc["dark", "labeled"] == 0


def test_markdown_table_renders_rows():
    text = markdown_table(pd.DataFrame({"class": ["bright"], "beads": [3]}))
    assert text.splitlines() == ["| class | beads |", "|---|---|", "| bright | 3 |"]
