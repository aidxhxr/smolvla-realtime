import json

from smolvla_rt.deploy import summarize, wilson_interval
from smolvla_rt.report import render, robot_table, write_readme


def test_wilson_interval_stays_in_unit_range_at_the_extremes():
    assert wilson_interval(0, 0) == (0.0, 0.0)
    lo, hi = wilson_interval(0, 20)
    assert lo == 0.0 and 0 < hi < 0.2
    lo, hi = wilson_interval(20, 20)
    assert 0.8 < lo < 1.0 and hi == 1.0


def _trial(strategy, success, late=0):
    return {
        "strategy": strategy,
        "success": success,
        "duration_s": 12.0,
        "loop": {"late_ticks": late, "max_tick_gap_ms": 40.0},
    }


def test_summarize_groups_trials_by_strategy(tmp_path):
    path = tmp_path / "trials.jsonl"
    rows = [_trial("lerobot", True, 3), _trial("lerobot", False, 5), _trial("rtc", True), _trial("rtc", True)]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    s = summarize(path)
    assert s["lerobot"]["successes"] == 1 and s["lerobot"]["late_ticks_per_trial"] == 4
    assert s["rtc"]["success_rate"] == 1.0


def test_robot_table_says_when_no_trials_exist(tmp_path):
    assert "No trials recorded yet" in robot_table(tmp_path)


def test_write_readme_only_touches_marked_sections(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text("intro\n<!-- report:robot -->\nold\n<!-- /report:robot -->\noutro\n")
    done = write_readme(readme, {"robot": "| new |", "latency": "| unused |"})
    assert done == ["robot"]
    assert readme.read_text() == "intro\n<!-- report:robot -->\n| new |\n<!-- /report:robot -->\noutro\n"


def test_render_skips_missing_results(tmp_path):
    assert set(render(tmp_path)) == {"robot"}
