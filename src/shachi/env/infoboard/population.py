"""Synthetic population: who the agents are, and who counts as a neighbour.

The CSV is one row per person with household coordinates and a BFI-2 profile
(see ``scripts/build_population.py`` for how it is assembled). Two things are
read out of it:

* **personas** — the demographic and personality description each agent is given.
  Search budgets are assigned independently of personas; personas make the
  population diverse rather than determining the experimental condition.
* **neighbours** — the m nearest people by household coordinate. Members of the
  same household sit at distance zero, so they come first automatically. This
  provides a reproducible local-neighbour relation without a separate graph.
"""

import csv
import math
import random
from dataclasses import dataclass
from pathlib import Path

BIG_FIVE = ("extraversion", "agreeableness", "conscientiousness", "neuroticism", "openness")

# Wording for the five factors, low end first. Rendered into the persona so the
# agent reads a description rather than a number it has no scale for.
_FACTOR_WORDS: dict[str, tuple[str, str]] = {
    "extraversion": ("reserved and quiet", "outgoing and talkative"),
    "agreeableness": ("blunt and skeptical of others", "warm and trusting"),
    "conscientiousness": ("casual and spontaneous", "organised and careful"),
    "neuroticism": ("calm and hard to upset", "anxious and easily worried"),
    "openness": ("practical and conventional", "curious and imaginative"),
}


def _describe(factor: str, score: float) -> str:
    """Turn a 0..1 factor score into a phrase, with a neutral middle band."""
    low, high = _FACTOR_WORDS[factor]
    if score < 0.35:
        return low
    if score > 0.65:
        return high
    return f"neither especially {low.split()[0]} nor {high.split()[0]}"


@dataclass(frozen=True)
class Person:
    """One row of the population."""

    person_id: str
    household_id: str
    latitude: float
    longitude: float
    age: int
    gender: str
    family_type: str
    big_five: dict[str, float]

    def persona(self) -> str:
        traits = ", ".join(_describe(factor, self.big_five[factor]) for factor in BIG_FIVE)
        return (
            f"You are {self.age} years old, {self.gender}, living in a household of type "
            f"'{self.family_type}'. In temperament you are {traits}."
        )


def load_people(path: Path) -> list[Person]:
    """Read the merged population file. Rows without coordinates are an error."""
    people: list[Person] = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if not row.get("latitude") or not row.get("longitude"):
                raise ValueError(f"person {row.get('person_id')} has no household coordinate")
            people.append(
                Person(
                    person_id=row["person_id"],
                    household_id=row["household_id"],
                    latitude=float(row["latitude"]),
                    longitude=float(row["longitude"]),
                    age=int(row["age"]),
                    gender=row["gender"],
                    family_type=row["family_type"],
                    big_five={factor: float(row[factor]) for factor in BIG_FIVE},
                )
            )
    if not people:
        raise ValueError(f"{path}: no rows")
    return people


def sample_by_household(people: list[Person], num_agents: int, seed: int) -> list[Person]:
    """Draw whole households until the target size is reached.

    Sampling individuals would cut households apart, while the neighbour relation
    is built on households. Drawing whole households keeps the co-residence
    structure intact. The result may overshoot
    the target slightly rather than split the last household.
    """
    by_household: dict[str, list[Person]] = {}
    for person in people:
        by_household.setdefault(person.household_id, []).append(person)

    household_ids = sorted(by_household)
    random.Random(seed).shuffle(household_ids)

    drawn: list[Person] = []
    for household_id in household_ids:
        if len(drawn) >= num_agents:
            break
        drawn.extend(by_household[household_id])
    if len(drawn) < num_agents:
        raise ValueError(f"population has {len(drawn)} people, fewer than the {num_agents} requested")
    return drawn


def _distance(a: Person, b: Person) -> float:
    """Planar distance in degrees. The village spans well under a kilometre, so
    the flat approximation is far below the noise in a synthetic coordinate."""
    return math.hypot(a.latitude - b.latitude, a.longitude - b.longitude)


def nearest_neighbours(people: list[Person], num_neighbours: int) -> dict[int, list[int]]:
    """Map each agent index to the indices of its m nearest others.

    Ties are broken by index so the relation is deterministic. Same-household
    members are at distance zero and therefore always come first.
    """
    neighbours: dict[int, list[int]] = {}
    for index, person in enumerate(people):
        ranked = sorted(
            (other for other in range(len(people)) if other != index),
            key=lambda other: (_distance(person, people[other]), other),
        )
        neighbours[index] = ranked[:num_neighbours]
    return neighbours
