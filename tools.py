"""Інструменти агента для аналізу стану ноутбука (Завдання 1).

Усі інструменти лише читають дані з файлу кейсу і нічого не змінюють.
Контракти інструментів і формат даних: docs/tools.md.
"""

# ── Інструмент 1: get_inventory ──────────────────────────────────
# Призначення (коли LLM має його викликати): Отримати інвентарний список ноутбука
# Схема входу (поле → правило валідації): inventory.py - опис схеми входу
# Що читає з кейсу: data/sample_case/inventory.json
# Що повертає: dict - інвентарний список ноутбука
# Граничні випадки: raise ValueError(f"Файл {file_path} не є валідним JSON")

# ── Інструмент 3: compare_snapshots ──────────────────────────────
# Призначення: Порівняти інвентарний список ноутбука
# Схема входу: compare_snapshots.py - опис схеми входу
# Що читає з кейсу: data/sample_case/inventory.json
# Що повертає: dict - порівняння інвентарного списку і метрик ресурсів ноутбука
# Граничні випадки: raise ValueError(f"Файл {file_path} не є валідним JSON")


from typing import Any, get_args, Annotated

from pathlib import Path

import json

from langchain_core.tools import tool
from pydantic import BaseModel, Field, field_validator, model_validator, AfterValidator
from datetime import datetime

from config import ALL_INVENTORY, INVENTORY_PATH, INVENTORY_SECTIONS, timezone, ALL_METRICS, METRIC_FIELDS, METRICS_PATH
import config


def _convert_to_config_timezone(v:datetime) -> datetime:
    """Перевірка дат, конвертація в config.timezone"""
    
    if v.tzinfo is None:
        # додаємо timezone config.timezone
        v = v.replace(tzinfo=timezone)
    elif v.tzinfo != timezone:
        # переводимо в timezone config.timezone
        v = v.astimezone(timezone)
    return v

def _end_less_now(v:datetime) -> datetime:
    """Перевірка дати на те, щоб вона була раніше за поточний час"""
    if v > config.now():
        raise ValueError("Кінець періоду повинен бути раніше за поточний час")
    return v

LocalDatetime = Annotated[datetime, AfterValidator(_convert_to_config_timezone), AfterValidator(_end_less_now)]

def _normalize_choiсes(v: Any, allowed: tuple[str], choiсes_name: str) -> list[str]:    
    """ Нормалізація обраних секцій, метрик: перевести в нижній регістр та перевірити на валідність"""
    if isinstance(v, str):
        v = [v]
    if not isinstance(v, list):
        raise ValueError(f"{choiсes_name.capitalize()} повинні бути списком з рядків")
    if not all(isinstance(item, str) for item in v):
        raise ValueError(f"{choiсes_name.capitalize()} повинні бути списком з рядків")
    
    v = [item.lower().strip() for item in v]
    bad = [item for item in v if item not in allowed]
    if bad:   
        # якщо є невідомі, то повертаємо помилку
        raise ValueError(
            f"Невідомі {choiсes_name}: {', '.join(bad)}. "
            f"Допустимі {choiсes_name}: {', '.join(allowed)}"
        )            

    # повертаємо список без дублів
    return list(dict.fromkeys(v))


# ── Pydantic-схема для параметрів tool ───────────────────────────
class MetricsInput(BaseModel):
    """ Параметри для запиту метрик """
    start: LocalDatetime = Field(description="Початок періоду отримання метрик (наприклад 2026-11-21 14:00:00+01:00)")
    end: LocalDatetime = Field(description="Кінець періоду отримання метрик (наприклад 2026-11-21 15:00:00+01:00)")
    metrics: list[ALL_METRICS] = Field(default=[], validate_default=True, description="Перелік метрик, які потрібно отримати (cpu, ram, disk). Пустий перелік - всі метрики")


    @model_validator(mode="after")
    def validate_dates(self) -> "MetricsInput":
        """Перевірка дат на те, щоб початок був раніше за кінець"""
        if self.start > self.end:
            raise ValueError("Початок періоду повинен бути раніше закінчення")
        return self


    @field_validator("metrics", mode="before")
    @classmethod
    def normalize_metrics(cls, v:Any) -> list[ALL_METRICS]:
        """ Нормалізація метрик: перевести в нижній регістр та перевірити на валідність"""
        return _normalize_choiсes(v, get_args(ALL_METRICS),"метрики")


def _load_metrics(path: Path) -> list[dict]:
    """ Прочитати файл метрик і повернути список записів. """
    with open(path, encoding="utf-8") as f:
        return json.load(f)["samples"]


def _in_period(metrics: list[dict], start: datetime, end: datetime) -> list[dict]:
     """Залишити записи, час яких у межах [start, end]."""
     return [r for r in metrics if start <= datetime.fromisoformat(r["timestamp"]) <= end]


def _summarize(values: list[float]) -> dict:
    return {
        "min": min(values),
        "max": max(values),
        "avg": round(sum(values)/len(values),2),
    }


def _snapshot_at(snapshots: list[dict], moment: datetime) -> dict|None:
    """Найближчий знімок не пізніше за moment, або None"""
    valid = [v for v in snapshots if datetime.fromisoformat(v["collected_at"]) <= moment]
    last = max(valid, key=lambda v: datetime.fromisoformat(v["collected_at"]), default=None)
    return last


def _matches(record: dict, fields: list[str], query: str) -> bool:
    
    for field in fields:
        value = record.get(field)
        if isinstance(value, str):
            if query.casefold() in value.casefold():
                return True
    return False


@tool(args_schema=MetricsInput)
def get_resource_metrics(start: datetime, end: datetime, metrics: list[str]) -> dict:
    """Отримати метрики ресурсів ноутбука за заданий період часу включно
    
    Використовуй цей інструмент для отримання метрик ресурсів ноутбука за заданий період часу включно.

    Args:
    start: datetime - початок періоду отримання метрик (наприклад 2026-11-21 14:00:00+01:00)
    end: datetime - кінець періоду отримання метрик (наприклад 2026-11-21 15:00:00+01:00)
    metrics: list[ALL_METRICS] - перелік метрик, які потрібно отримати (cpu, ram, disk). Порожній перелік - всі метрики

    Returns:
    dict - метрики ресурсів ноутбука за заданий період часу включно
    
    """

    points = _in_period(_load_metrics(METRICS_PATH), start, end)
    if not points:
        return {
            "start": start.isoformat(),
            "end": end.isoformat(),
            "metrics_count": 0,
            "messages": ["За цей період даних немає"],
        }
    result = {
        "start": start.isoformat(),
        "end": end.isoformat(),
        "metrics_count": len(points),
        "messages": [],
    }
    
    for metric in metrics or METRIC_FIELDS:
        result[metric] = {
            field: _summarize([p[metric][field] for p in points])
            for field in METRIC_FIELDS[metric]
        }

    return result


class InventoryInput(BaseModel):
    """ Параметри для запиту інвентаризації """
    at: LocalDatetime = Field(default_factory=config.now, validate_default=True, description="Момент часу на який отримати інвентаризацію (наприклад 2026-11-21 14:00:00+01:00). Якщо не передано - поточний момент.")
    sections: list[ALL_INVENTORY] = Field(default=[], validate_default=True, description="Перелік секцій, які потрібно отримати (hardware, os, drivers, software, startup, services). Пустий перелік - всі секції")
    query: str|None = Field(default=None, validate_default=True, description="Текст для пошуку. Шукається без урахування регістру в назвах, типах, моделях, виробниках, постачальниках, видавцях, командах запуску, редакціях ОС. Повертається запис цілком. Приклад 'nvidia'. Не передавай, якщо потрібні всі дані.")

    @field_validator("sections", mode="before")
    @classmethod
    def normalize_sections(cls, v:Any) -> list[ALL_INVENTORY]:
        """ Нормалізація секцій: перевести в нижній регістр та перевірити на валідність"""
        return _normalize_choiсes(v, get_args(ALL_INVENTORY),"секції")

    @field_validator("query", mode="after")
    @classmethod
    def normalize_query(cls, v:str|None) -> str|None:
        """ Нормалізація query: Пуста стрічка перетворюється в None, зробити strip"""
        if v is not None:
            v = v.strip()
        return None if v == "" else v


def _load_inventory(path: Path) -> list[dict]:
    """ Прочитати файл інвентаризації і повернути список записів. """
    with open(path, encoding="utf-8") as f:
        return json.load(f)["snapshots"]


@tool(args_schema=InventoryInput)
def get_inventory(at: datetime, sections: list[str], query: str|None) -> dict:
    """Опис системи ноутбука на заданий момент: залізо, ОС, драйвери, встановлені
    програми, автозапуск і служби.

    Використовуй, коли користувач питає, що встановлено, що запускається разом із
    системою, яка версія драйвера чи ОС, або яким був стан системи на певну дату.

    Повертає записи по секціях із найсвіжішого знімка, зробленого не пізніше за
    вказаний момент, дату цього знімка, його вік у годинах і позначку, чи він застарілий.
    Якщо даних немає або нічого не знайдено, причину пояснює поле messages.
    """

    messages = []

    snapshot = _snapshot_at(_load_inventory(INVENTORY_PATH), at)
    if snapshot is None:
        return {
            "at": at.isoformat(),
            "snapshot_at": None,
            "age_hours": None,
            "sections": {},
            "query": query,
            "stale": None,
            "messages": ["На цей момент знімків інвентаризації немає"],
        }
    
    age_hours = round(((at - datetime.fromisoformat(snapshot["collected_at"])).total_seconds() / 3600), 1)
    stale = age_hours > config.MAX_SNAPSHOT_AGE_HOURS
    if stale:
        messages.append("Дані інвентаризації застарілі")

    result = {
        "at": at.isoformat(),
        "snapshot_at": snapshot["collected_at"],
        "age_hours": age_hours,
        "sections": {},
        "query": query,
        "stale": stale,
        "messages": messages,
    }    

    if not stale or config.RETURN_STALE_INVENTORY:
        for section in sections or INVENTORY_SECTIONS:
            search_fields = INVENTORY_SECTIONS[section]["search"]
            section_data = [d for d in snapshot["sections"][section] if query is None or _matches(d, search_fields, query)]
            result["sections"][section] = section_data

        if all(not d for d in result["sections"].values()) and query:
            messages.append("За запитом нічого не знайдено")

    return result
