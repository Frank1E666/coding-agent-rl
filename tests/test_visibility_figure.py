"""The README's pass-rate figure is generated from the published counts."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import visibility_figure  # noqa: E402


def test_the_figures_match_the_data():
    assert visibility_figure.main(["--check"]) == 0


def test_a_bar_shows_the_total_and_the_part_before_any_test_contact():
    tasks = {"a": [4, 2, 1], "b": [4, 0, 0]}
    assert visibility_figure.rates({"tasks": tasks}) == (12.5, 25.0)
    pools = {name: {"tasks": tasks} for name, _, _ in visibility_figure.ROWS}
    drawing = visibility_figure.figure(pools, "en")
    assert drawing.count(">25.00%<") == drawing.count(">12.50%<") == len(visibility_figure.ROWS)
