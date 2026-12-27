from evals.chunk_report import format_report, percentile


def test_percentile_is_nearest_rank() -> None:
    values = list(range(1, 101))
    assert [percentile(values, p) for p in (50, 95, 100)] == [50, 95, 100]
    assert percentile([7], 50) == 7


def test_report_has_a_row_per_source_and_a_total() -> None:
    report = format_report({"slack": 2, "jira": 1}, {"slack": [30, 10, 20], "jira": [40]})
    rows = [line.split() for line in report.splitlines()[2:]]
    assert rows == [
        ["jira", "1", "1", "1.0", "40", "40", "40", "40", "40"],
        ["slack", "2", "3", "1.5", "10", "20", "30", "30", "60"],
        ["TOTAL", "3", "4", "1.3", "10", "20", "40", "40", "100"],
    ]
