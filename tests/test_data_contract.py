"""Контракт даних: кожен знімок має всі секції, поля пошуку й унікальні ключі."""

from config import INVENTORY_PATH, INVENTORY_SECTIONS
from tools import _load_inventory


def test_inventory_sections():
    snapshots = _load_inventory(INVENTORY_PATH)

    problems = []
    for snap in snapshots:
        when = snap["collected_at"]
        for section, spec in INVENTORY_SECTIONS.items():
            records = snap["sections"].get(section)
            if records is None:
                problems.append(f"{when}: немає розділу {section}")
                continue
            needed = [spec["key"], *spec["search"]]
            for rec in records:
                missing = [f for f in needed if f not in rec]
                if missing:
                    problems.append(f"{when} {section}: немає полів {missing}")
            keys = [rec.get(spec["key"]) for rec in records]
            if len(keys) != len(set(keys)):
                problems.append(f"{when} {section}: ключ {spec['key']} не унікальний")

    assert not problems, "\n".join(problems[:10])
