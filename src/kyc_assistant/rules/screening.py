"""Screening of customer names against the UN Security Council consolidated sanctions list.

The list is public (scsanctions.un.org) and downloaded as XML. Each individual is indexed under
its name and its aliases. A customer is a potential match when the full names are close
(rapidfuzz token-set ratio) and share at least two tokens; the date of birth, when both are
known, is reported as supporting or contradicting evidence. A potential match is never cleared
by the machine: the case goes to a human reviewer, who sees the list entry.
"""

from __future__ import annotations

import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from rapidfuzz import fuzz

from kyc_assistant.reading.normalize import norm_text

NAME_TAGS = ("FIRST_NAME", "SECOND_NAME", "THIRD_NAME", "FOURTH_NAME")


@dataclass
class ListedPerson:
    reference: str
    list_type: str
    given_names: str
    surname: str
    names: list[str]  # primary name and aliases, normalised
    birth_dates: list[date] = field(default_factory=list)
    listed_on: str = ""

    @property
    def full_name(self) -> str:
        return f"{self.given_names} {self.surname}".strip()


@dataclass
class ScreeningHit:
    person: ListedPerson
    matched_name: str
    score: float
    birth_date_match: bool | None  # None when a date is missing on either side


def download(url: str, target: Path) -> Path:
    if not target.exists():
        tmp = target.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        ET.parse(tmp)  # fails here if the file is not the XML list
        tmp.rename(target)
    return target


def _text(node: ET.Element | None, tag: str) -> str:
    child = node.find(tag) if node is not None else None
    return (child.text or "").strip() if child is not None and child.text else ""


def load_list(path: Path) -> list[ListedPerson]:
    root = ET.parse(path).getroot()
    people = []
    for ind in root.iter("INDIVIDUAL"):
        parts = [_text(ind, t) for t in NAME_TAGS]
        given, surname = parts[0], " ".join(p for p in parts[1:] if p)
        names = {norm_text(" ".join(p for p in parts if p))}
        for alias in ind.iter("INDIVIDUAL_ALIAS"):
            if _text(alias, "QUALITY") in ("Good", "a.k.a.", "") and _text(alias, "ALIAS_NAME"):
                names.add(norm_text(_text(alias, "ALIAS_NAME")))
        births = []
        for dob in ind.iter("INDIVIDUAL_DATE_OF_BIRTH"):
            raw = _text(dob, "DATE")
            if raw and _text(dob, "TYPE_OF_DATE") in ("EXACT", ""):
                try:
                    births.append(date.fromisoformat(raw[:10]))
                except ValueError:
                    pass
        names.discard("")
        if names:
            people.append(
                ListedPerson(
                    reference=_text(ind, "REFERENCE_NUMBER"),
                    list_type=_text(ind, "UN_LIST_TYPE"),
                    given_names=given,
                    surname=surname,
                    names=sorted(names),
                    birth_dates=births,
                    listed_on=_text(ind, "LISTED_ON"),
                )
            )
    return people


class Screener:
    def __init__(self, people: list[ListedPerson], threshold: float = 88, min_tokens: int = 2):
        self.people, self.threshold, self.min_tokens = people, threshold, min_tokens

    def screen(self, full_name: str, birth_date: date | None = None) -> list[ScreeningHit]:
        query = norm_text(full_name)
        q_tokens = set(query.split())
        if len(q_tokens) < 1:
            return []
        hits = []
        for person in self.people:
            best, best_name = 0.0, ""
            for name in person.names:
                if len(q_tokens & set(name.split())) < min(self.min_tokens, len(q_tokens)):
                    continue
                score = fuzz.token_set_ratio(query, name)
                if score > best:
                    best, best_name = score, name
            if best >= self.threshold:
                dob = None
                if birth_date and person.birth_dates:
                    dob = birth_date in person.birth_dates
                hits.append(ScreeningHit(person, best_name, best, dob))
        return sorted(hits, key=lambda h: (-h.score, h.birth_date_match is False))
