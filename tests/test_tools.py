import pytest
import typing
from pydantic import ValidationError

from datetime import datetime, timedelta
from config import timezone
import config

from tools import MetricsInput, ALL_METRICS, get_resource_metrics, _summarize
from tools import InventoryInput, ALL_INVENTORY, _load_inventory, _snapshot_at, _matches, get_inventory


def test_metrics_validate_dates():
    with pytest.raises(ValidationError, match="Початок періоду повинен бути раніше закінчення"):
        MetricsInput(start=datetime(2026, 10, 23, 14, 55, 0), end=datetime(2026, 10, 23, 14, 50, 0))


def test_metrics_convert_naive_datetime_to_timezone():
    start = datetime(2026, 10, 23, 8, 0, 0)
    end = datetime(2026, 10, 23, 22, 0, 0)
    sample = MetricsInput(start=start, end=end)
    assert sample.start == start.replace(tzinfo=timezone)
    assert sample.end == end.replace(tzinfo=timezone)


def test_metrics_end_less_now():
    with pytest.raises(ValidationError, match="Кінець періоду повинен бути раніше за поточний час"):
        MetricsInput(start=datetime(2026, 10, 23, 8, 0, 0), end=datetime.now(timezone) + timedelta(hours=1))


def test_metrics_remove_duplicates():
    sample = MetricsInput(start=datetime(2026, 10, 23, 8, 0, 0), end=datetime(2026, 10, 23, 22, 0, 0), metrics=["cpu", "ram", "disk", "cpu"])
    assert sample.metrics == ["cpu", "ram", "disk"]


def test_metrics_validate_unknown():
    with pytest.raises(
        ValidationError, 
        match=f"Невідомі метрики: gpu\. Допустимі метрики: {', '.join(typing.get_args(ALL_METRICS))}"
    ):
        MetricsInput(start=datetime(2026, 10, 23, 8, 0, 0), end=datetime(2026, 10, 23, 22, 0, 0), metrics=["cpu", "ram", "disk", "gpu"])


def test_metrics_normalize():
    sample = MetricsInput(start=datetime(2026, 10, 23, 8, 0, 0), end=datetime(2026, 10, 23, 22, 0, 0), metrics="cpu ")
    assert sample.metrics == ["cpu"]

    sample = MetricsInput(start=datetime(2026, 10, 23, 8, 0, 0), end=datetime(2026, 10, 23, 22, 0, 0), metrics=["CPU", " RAM ", "DISK"])
    assert sample.metrics == ["cpu", "ram", "disk"]


def test_summarize():
    assert _summarize([1, 2, 3]) == {"min": 1, "max": 3, "avg": 2.0}


def test_metrics_get_resource():
    metrics = get_resource_metrics.invoke({
        "start": datetime(2026, 11, 21, 14, 0, 0), 
        "end": datetime(2026, 11, 21, 15, 0, 0), 
        "metrics": ["cpu", "ram", "disk"],
    })
    
    expected_metrics = {
        "start": "2026-11-21T14:00:00+01:00",
        "end": "2026-11-21T15:00:00+01:00",
        "metrics_count": 13,
        "cpu": {
            "usage_percent": {"min": 17.7, "max": 84.8, "avg": 73.55},
        },
        "ram": {
            "used_percent": {"min": 78.3, "max": 87.4, "avg": 83.52},
            "used_bytes": {"min": 26_903_675_142, "max": 30_030_411_333, "avg": 28_695_667_650.31},
            "total_bytes": {"min": 34_359_738_368, "max": 34_359_738_368, "avg": 34_359_738_368},
        },
        "disk": {
            "used_percent": {"min": 78.4, "max": 78.6, "avg": 78.5},
            "used_bytes": {"min": 784_160_630_636, "max": 786_161_040_408, "avg": 785_160_835_522.0},
            "total_bytes": {"min": 1_000_204_886_016, "max": 1_000_204_886_016, "avg": 1_000_204_886_016},
        },
        "messages": [],
    }
    
    assert metrics == expected_metrics


def test_metrics_get_resource_no_data():
    metrics = get_resource_metrics.invoke({
        "start": datetime(2026, 10, 21, 14, 0, 0), 
        "end": datetime(2026, 10, 21, 15, 0, 0), 
        "metrics": ["cpu", "ram", "disk"],
    })
    
    expected_metrics = {
        "start": "2026-10-21T14:00:00+02:00",
        "end": "2026-10-21T15:00:00+02:00",
        "metrics_count": 0,
        "messages": ["За цей період даних немає"],
    }
    
    assert metrics == expected_metrics

def test_sections_remove_duplicates():
    sample = InventoryInput(at=datetime(2026, 10, 23, 8, 0, 0), sections=["  hardware ", "DRIVERS", "os", "OS"])
    assert sample.sections == ["hardware", "drivers", "os"]


def test_sections_validate_unknown():
    with pytest.raises(
        ValidationError, 
        match=f"Невідомі секції: driver\. Допустимі секції: {', '.join(typing.get_args(ALL_INVENTORY))}"
    ):
        InventoryInput(at=datetime(2026, 10, 23, 8, 0, 0), sections=["hardware", "drivers", "driver"])


def test_sections_query_None():
    sample = InventoryInput(at=datetime(2026, 10, 23, 8, 0, 0), sections=["hardware"], query=None)
    assert sample.sections == ["hardware"]


def test_sections_at_default(monkeypatch):
    monkeypatch.setattr(config, "FIXED_NOW", datetime(2026, 11, 23, 8, 0, 0, tzinfo=config.timezone))
    sample = InventoryInput()
    assert sample.at == datetime(2026, 11, 23, 8, 0, 0, tzinfo=config.timezone)


def test_snapshot_at_before():
    snapshots = _load_inventory(config.INVENTORY_PATH)
    last = _snapshot_at(snapshots, datetime(2026, 10, 22, 4, 0, 0, tzinfo=config.timezone))
    assert last["collected_at"] == "2026-10-22T03:00:00+02:00"


def test_snapshot_at_exact():
    snapshots = _load_inventory(config.INVENTORY_PATH)
    last = _snapshot_at(snapshots, datetime(2026, 10, 22, 3, 0, 0, tzinfo=config.timezone))
    assert last["collected_at"] == "2026-10-22T03:00:00+02:00"


def test_snapshot_at_none():
    snapshots = _load_inventory(config.INVENTORY_PATH)
    last = _snapshot_at(snapshots, datetime(2026, 10, 20, 3, 0, 0, tzinfo=config.timezone))
    assert last == None

@pytest.mark.parametrize(
    "fields, query, expected",
    [
        (["name", "type"],"laptop", True),
        (["manufacturer"],"demo", True),
        (["name", "type"],"notebook", False),
        (["serial"], "x", False),
        (["ram_total_bytes"], "343", False),
    ])
def test_snapshot_match(fields, query, expected):
    record = {
        "name": "Demo Laptop 16",
        "type": "laptop",
        "manufacturer": "Demo",
        "model": "Demo Laptop 16",
        "cpu": "8-core x86_64",
        "ram_total_bytes": 34359738368,
        "disk_total_bytes": 1000204886016
    }
    assert _matches(record, fields, query) == expected


@pytest.mark.parametrize(
    "query, expected",
    [
        ("laptop", "laptop"),
        ("Laptop", "Laptop"),
        (" Laptop  ", "Laptop"),
        ("   ", None),
        (None, None),
    ])
def test_inventory_query(query, expected):
    result = InventoryInput(query=query)
    assert result.query == expected


def test_inventory_query_validation_error():
    with pytest.raises(ValidationError):
        InventoryInput(query=123)


def test_inventory_get_inventory():
    at = datetime(2026, 11, 21, 14, 0, 0)
    snapshot = get_inventory.invoke({
        "at": at,
    })

    snapshots = _load_inventory(config.INVENTORY_PATH)
    expected_sections = _snapshot_at(snapshots, at.replace(tzinfo=config.timezone))["sections"]
        
    expected_snapshot = {
        "at": "2026-11-21T14:00:00+01:00",
        "snapshot_at": "2026-11-21T03:00:00+01:00",
        "age_hours": 11.0,
        "sections": expected_sections,
        "query": None,
        "stale": False,
        "messages": [],
    }
    
    assert snapshot == expected_snapshot

@pytest.mark.parametrize(
    "sections, query, expected_sections",
    [
        (["os","services"], None, ["os","services"]),
        (["os","services"], "zzz", ["os","services"]),
    ]
)
def test_inventory_get_inventory_sections(sections, query, expected_sections):
    at = datetime(2026, 11, 21, 14, 0, 0)
    snapshot = get_inventory.invoke({
        "at": at,
        "sections": sections,
        "query": query,
    })
    
    assert list(snapshot["sections"].keys()) == expected_sections


@pytest.mark.parametrize(
    "section, query, expected_section_data",
    [
        ("software", "python", [{"name": "Python", "version": "3.12.7", "publisher": "Python Software Foundation"}]),
        ("software", "explorer", []),
        ("drivers", "gpu", [
            {"device": "GPU (discrete)","provider": "NVIDIA","version": "566.36"},
            {"device": "GPU (integrated)","provider": "Intel","version": "32.0.101.6078"},
        ]),
    ]
)
def test_inventory_get_inventory_query(section, query, expected_section_data):
    at = datetime(2026, 10, 22, 14, 0, 0)
    snapshot = get_inventory.invoke({
        "at": at,
        "sections": [section],
        "query": query,
    })
    
    assert snapshot["sections"][section] == expected_section_data


def test_inventory_at_early_first_snapshot():
    at = datetime(2026, 9, 22, 14, 0, 0)
    snapshot = get_inventory.invoke({
        "at": at,
    })
    
    assert snapshot["sections"] == {}
    assert snapshot["at"] == "2026-09-22T14:00:00+02:00"
    assert snapshot["snapshot_at"] is None
    assert snapshot["messages"] == ["На цей момент знімків інвентаризації немає"]


def test_inventory_return_stale_true(monkeypatch):

    monkeypatch.setattr(config, "MAX_SNAPSHOT_AGE_HOURS", 1)
    monkeypatch.setattr(config, "RETURN_STALE_INVENTORY", True)

    at = datetime(2026, 10, 22, 8, 0, 0)
    snapshot = get_inventory.invoke({
        "at": at,
    })
    
    assert snapshot["sections"] != {}
    assert snapshot["stale"] is True
    assert snapshot["messages"] == ["Дані інвентаризації застарілі"]

def test_inventory_return_stale_false(monkeypatch):

    monkeypatch.setattr(config, "MAX_SNAPSHOT_AGE_HOURS", 1)
    monkeypatch.setattr(config, "RETURN_STALE_INVENTORY", False)

    at = datetime(2026, 10, 22, 8, 0, 0)
    snapshot = get_inventory.invoke({
        "at": at,
    })
    
    assert snapshot["sections"] == {}
    assert snapshot["stale"] is True
    assert snapshot["messages"] == ["Дані інвентаризації застарілі"]


def test_inventory_stale_at_threshold(monkeypatch):

    monkeypatch.setattr(config, "MAX_SNAPSHOT_AGE_HOURS", 1)
    monkeypatch.setattr(config, "RETURN_STALE_INVENTORY", True)

    at = datetime(2026, 10, 22, 4, 0, 0)
    snapshot = get_inventory.invoke({
        "at": at,
    })
    
    assert snapshot["sections"] != {}
    assert snapshot["stale"] is False
    assert snapshot["messages"] == []


def test_inventory_return_two_messages(monkeypatch):

    monkeypatch.setattr(config, "MAX_SNAPSHOT_AGE_HOURS", 1)
    monkeypatch.setattr(config, "RETURN_STALE_INVENTORY", True)

    at = datetime(2026, 10, 22, 8, 0, 0)
    snapshot = get_inventory.invoke({
        "at": at,
        "query": "zzz",
    })
    
    assert snapshot["sections"] == {"hardware": [], "os": [], "drivers": [], "software": [], "startup": [], "services": []}
    assert snapshot["stale"] is True
    assert snapshot["messages"] == ["Дані інвентаризації застарілі","За запитом нічого не знайдено"]


def test_inventory_query_not_found(monkeypatch):

    at = datetime(2026, 10, 22, 8, 0, 0)
    snapshot = get_inventory.invoke({
        "at": at,
        "query": "zzz",
    })
    
    assert snapshot["sections"] == {"hardware": [], "os": [], "drivers": [], "software": [], "startup": [], "services": []}
    assert snapshot["stale"] is False
    assert snapshot["messages"] == ["За запитом нічого не знайдено"]
