"""Разбор вопроса: какие организации и какие отчёты (год, период) в нём подразумеваются."""

import re
from dataclasses import dataclass, field

ORG_PATTERNS = {
    "sber": r"сбербанк|(?<![а-я])сбер(?:а|у|ом|е)?(?![а-я])",
    "vtb": r"(?<![а-я])втб",
    "tbank": r"(?<![а-я])т-?\s?банк|тинькофф",
    "domrf": r"дом\.?\s?рф|домрф",
    "mkb": r"московск\w*\s+кредитн|(?<![а-я])мкб",
    "rshb": r"россельхоз|(?<![а-я])рсхб",
    "sovkom": r"совком",
    "alfa": r"альфа",
    "gpb": r"газпромбанк|(?<![а-я])нпф(?![а-я])",
}

YEAR = r"(20[12]\d)"
HALF_YEAR = r"(?:шест\w*|6)\s+месяц|полугод|30\s+июня|промежуточн"


@dataclass
class QueryInfo:
    orgs: list = field(default_factory=list)
    # (год, период) -> вес: насколько вероятно, что ответ лежит в этом отчёте
    targets: dict = field(default_factory=dict)


def _add(targets, key, weight):
    targets[key] = max(targets.get(key, 0.0), weight)


def detect_orgs(text):
    return [org for org, pattern in ORG_PATTERNS.items() if re.search(pattern, text)]


def analyze(question, context=None):
    """Организации и вероятные отчёты для вопроса.

    context — исходный вопрос пользователя, когда question — поисковый запрос агента:
    если в запросе нет банка, он берётся из context; периоды из context добавляются
    с полным весом, если в запросе своих дат нет, и с половинным — если есть.
    """
    info = _analyze(question)
    if context:
        base = _analyze(context)
        if not info.orgs:
            info.orgs = base.orgs
        scale = 0.5 if info.targets else 1.0
        for key, weight in base.targets.items():
            _add(info.targets, key, weight * scale)
    return info


def _analyze(question):
    text = question.lower().replace("ё", "е")
    info = QueryInfo(orgs=detect_orgs(text))
    targets = info.targets
    years = {int(y) for y in re.findall(rf"(?<!\d){YEAR}(?!\d)", text)}
    half_year = bool(re.search(HALF_YEAR, text))

    # Слабые сигналы: любой упомянутый год.
    for year in years:
        _add(targets, (year, "annual"), 0.4)
        if half_year:
            _add(targets, (year, "6m"), 0.5)

    # Даты и периоды. Самая поздняя дата обычно задаёт отчёт, остальные — сравнительные данные.
    mentions = []  # (сортируемая дата, год, период)
    for year in re.findall(rf"30\s+июня\s+{YEAR}", text):
        mentions.append((int(year) + 0.5, int(year), "6m"))
    for year in re.findall(rf"(?:31\s+декабря\s+|31\.12\.){YEAR}", text):
        year = int(year)
        mentions.append((year + 1.0, year, "annual"))
        _add(targets, (year + 1, "annual"), 0.3)  # дата как сравнительная в следующем годовом отчёте
    for year in re.findall(rf"(?:за|по итогам|по|в)\s+{YEAR}\s+г", text):
        mentions.append((int(year) + 1.0, int(year), "annual"))
    if mentions:
        latest = max(mentions)[0]
        for date, year, period in mentions:
            _add(targets, (year, period), 0.9 if date == latest else 0.6)

    # Явная ссылка на отчёт: «отчётности Группы ВТБ за 2025 год», «отчётности за шесть месяцев ... 2025 года».
    for match in re.finditer(rf"(?:отчет|информаци)\w*[^?]{{0,80}}?\sза\s[^?]{{0,50}}?{YEAR}", text):
        period = "6m" if re.search(HALF_YEAR, match.group(0)) else "annual"
        _add(targets, (int(match.group(1)), period), 1.0)
    return info
