"""Тести джерел відповіді: зв'язок виклику з результатом, помилки, виклики без результату."""

import pytest

from histories import history_full, history_no_repeat, history_sources
from response import collect_sources


@pytest.mark.parametrize(
    "history, expected",
    [
        (
            history_sources,
            [
                {
                    "tool": "get_inventory",
                    "args": {"sections": ["startup"]},
                    "result": '{"startup": ["Steam"]}',
                },
                {"tool": "get_resource_metrics", "args": {"metrics": ["cpu"]}, "result": '{"cpu": 42}'},
                {"tool": "compare_snapshots", "args": {"sections": ["os"]}, "result": '{"sections": {}}'},
            ],
        ),
        (
            history_full,
            [{"tool": "get_inventory", "args": {"sections": ["startup"]}, "result": '{"startup": []}'}],
        ),
        (history_no_repeat, [{"tool": "get_inventory", "args": {"sections": ["startup"]}, "result": "{}"}]),
        ([], []),
    ],
)
def test_collect_sources(history: list, expected: list):
    assert collect_sources(history) == expected
