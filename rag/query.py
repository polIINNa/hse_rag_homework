import re
from dataclasses import dataclass, field

BANK_PATTERNS = {
    "sber": r"сбер",
    "vtb": r"\bвтб\b",
    "tbank": r"т[-‑ ]?банк|тинькофф|\bткс\b",
    "domrf": r"дом\.?\s?рф",
    "mkb": r"московск\w*\s+кредитн\w*|\bмкб\b",
    "rshb": r"россельхоз|сельскохозяйствен\w*\s+банк|\bрсхб\b",
    "sovkom": r"совком",
    "alfa": r"альфа[-‑ ]?банк",
    "gpb": r"газпромбанк|\bнпф\b",
}

HALF_YEAR = r"шест\w*\s+месяц|6\s+месяц|полугоди|30\s+июня|промежуточн"


@dataclass
class QueryInfo:
    banks: list = field(default_factory=list)
    years: list = field(default_factory=list)
    half_year: bool = False


def parse_question(question):
    text = question.lower().replace("ё", "е")
    banks = [bank for bank, pattern in BANK_PATTERNS.items() if re.search(pattern, text)]
    years = sorted({int(y) for y in re.findall(r"\b(20[12]\d)\b", text)})
    return QueryInfo(banks=banks, years=years, half_year=bool(re.search(HALF_YEAR, text)))


def doc_bank(doc_id):
    return doc_id.split("_")[0]


def doc_year(doc_id):
    return int(doc_id.split("_")[1])
