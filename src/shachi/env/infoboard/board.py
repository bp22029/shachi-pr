"""The products x attributes table behind the information-board task.

An agent starts out knowing only the product names.  Every attribute value has
to be opened one cell at a time through the ``get_attribute`` tool. This makes
the search budget ``k`` an independently controlled variable: if a
single call returned the whole table, calling it more often would not increase
the information the agent holds.

The score matrix is deliberately built so that *no single attribute identifies
the best product*.  Each attribute is topped by a different product, and the
overall optimum wins only on the sum.  A model that opens one cell therefore
cannot answer well, which is what makes k=1 vs k=5 a meaningful contrast.
"""

import random
from dataclasses import dataclass, field

PRODUCT_LABELS: tuple[str, ...] = (
    "Product A",
    "Product B",
    "Product C",
    "Product D",
    "Product E",
)


@dataclass(frozen=True)
class AttributeSpec:
    """One column of the board.

    Attributes:
        key: The identifier the agent passes to the tool.
        direction: Human-readable statement of which end is preferable. Shown in
            the prompt so that "the best product" is well defined for the agent.
        values_by_score: Display value for each score from 1 (worst) to 5 (best).
    """

    key: str
    direction: str
    values_by_score: dict[int, str]


ATTRIBUTE_SPECS: tuple[AttributeSpec, ...] = (
    AttributeSpec(
        key="price",
        direction="lower is better",
        values_by_score={5: "$199", 4: "$249", 3: "$299", 2: "$349", 1: "$399"},
    ),
    AttributeSpec(
        key="battery_life",
        direction="longer is better",
        values_by_score={5: "20 hours", 4: "16 hours", 3: "12 hours", 2: "8 hours", 1: "4 hours"},
    ),
    AttributeSpec(
        key="weight",
        direction="lighter is better",
        values_by_score={5: "0.9 kg", 4: "1.1 kg", 3: "1.3 kg", 2: "1.5 kg", 1: "1.7 kg"},
    ),
    AttributeSpec(
        key="warranty",
        direction="longer is better",
        values_by_score={5: "5 years", 4: "4 years", 3: "3 years", 2: "2 years", 1: "1 year"},
    ),
)

# Rows are score profiles, not products: which row a display label gets is
# permuted per trial so that the answer cannot be guessed from the label.
# Column order matches ATTRIBUTE_SPECS.
#
# The profiles ensure that partial views do not reveal the overall winner by a
# trivial rule. Different rows top different attributes, while the total-score
# winner tops no single attribute.
SCORE_PROFILES: tuple[tuple[int, ...], ...] = (
    (5, 1, 5, 3),
    (3, 1, 1, 5),
    (3, 4, 1, 1),
    (4, 3, 4, 4),
    (4, 2, 1, 3),
)


@dataclass(frozen=True)
class BoardLayout:
    """One board shape: which products, which attributes, and the score matrix.

    The shape matters because the ratio of budget to cells decides which search
    strategy is even available. On the 20-cell board a budget of 5 is only
    enough to sweep one attribute across all products. A smaller board makes
    breadth affordable at the same budget.
    """

    name: str
    product_labels: tuple[str, ...]
    attribute_specs: tuple[AttributeSpec, ...]
    score_profiles: tuple[tuple[int, ...], ...]

    def __post_init__(self) -> None:
        rows = len(self.score_profiles)
        if rows != len(self.product_labels):
            raise ValueError(f"{self.name}: {rows} score rows for {len(self.product_labels)} products")
        for profile in self.score_profiles:
            if len(profile) != len(self.attribute_specs):
                raise ValueError(
                    f"{self.name}: a score row has {len(profile)} entries, expected {len(self.attribute_specs)}"
                )


DEFAULT_LAYOUT = BoardLayout(
    name="default",
    product_labels=PRODUCT_LABELS,
    attribute_specs=ATTRIBUTE_SPECS,
    score_profiles=SCORE_PROFILES,
)

# 3 products x 3 attributes = 9 cells, so a budget of 5 covers 56% instead of
# 25%. Column tops are row 0, row 0 and row 1; the total winner is row 2 (12 vs
# 11 and 8) and tops no column, which is the same property the default board has.
SMALL_LAYOUT = BoardLayout(
    name="small",
    product_labels=PRODUCT_LABELS[:3],
    attribute_specs=tuple(spec for spec in ATTRIBUTE_SPECS if spec.key != "weight"),
    score_profiles=(
        (5, 5, 1),
        (2, 1, 5),
        (4, 4, 4),
    ),
)

# 4 products x 3 attributes = 12 cells, so a budget of 5 covers 42%.
#
# The design rule the small board violates: to give every column a top that is
# *not* the overall winner, and give each of those tops to a different product,
# you need at least (attributes + 1) products. With 3x3 the three column tops
# have to share two products, so one product tops two columns and an agent that
# samples those two columns is actively misled. Here each column top is its own
# product (rows 0, 1, 2) and the winner (row 3, total 12 against 9) tops none.
MEDIUM_LAYOUT = BoardLayout(
    name="medium",
    product_labels=PRODUCT_LABELS[:4],
    attribute_specs=tuple(spec for spec in ATTRIBUTE_SPECS if spec.key != "weight"),
    score_profiles=(
        (5, 2, 2),
        (2, 5, 2),
        (2, 2, 5),
        (4, 4, 4),
    ),
)

LAYOUTS: dict[str, BoardLayout] = {layout.name: layout for layout in (DEFAULT_LAYOUT, SMALL_LAYOUT, MEDIUM_LAYOUT)}


def normalize_key(text: str) -> str:
    """Normalize a product or attribute name for tolerant lookup.

    Case, surrounding whitespace and the space/underscore/hyphen distinction are
    ignored.  Whether a lookup needed normalizing is recorded on the call, so a
    strict and a lenient format-error rate can both be reported afterwards.
    """
    return text.strip().lower().replace("-", "_").replace(" ", "_")


@dataclass(frozen=True)
class ProductBoard:
    """A single trial's board.

    Attributes:
        seed: The trial seed the board was generated from.
        layout: The board shape this was built from.
        product_labels: Product names in the order they are shown to the agent.
        attribute_keys: Attribute keys in the order they are shown to the agent.
        scores: Score in 1..5 for each (product label, attribute key) pair.
    """

    seed: int
    layout: BoardLayout
    product_labels: tuple[str, ...]
    attribute_keys: tuple[str, ...]
    scores: dict[tuple[str, str], int] = field(compare=False)

    @classmethod
    def from_seed(cls, seed: int, layout: BoardLayout = DEFAULT_LAYOUT) -> "ProductBoard":
        """Build a board whose row assignment and display order depend on the seed."""
        rng = random.Random(seed)

        labels = list(layout.product_labels)
        profiles = list(layout.score_profiles)
        rng.shuffle(profiles)

        scores: dict[tuple[str, str], int] = {}
        for label, profile in zip(labels, profiles):
            for spec, score in zip(layout.attribute_specs, profile):
                scores[(label, spec.key)] = score

        shown_labels = list(labels)
        rng.shuffle(shown_labels)
        shown_attributes = [spec.key for spec in layout.attribute_specs]
        rng.shuffle(shown_attributes)

        return cls(
            seed=seed,
            layout=layout,
            product_labels=tuple(shown_labels),
            attribute_keys=tuple(shown_attributes),
            scores=scores,
        )

    @property
    def num_cells(self) -> int:
        return len(self.product_labels) * len(self.attribute_keys)

    def resolve_product(self, product: str) -> str | None:
        """Return the canonical product label, or None if there is no such product."""
        wanted = normalize_key(product)
        for label in self.product_labels:
            if normalize_key(label) == wanted:
                return label
        return None

    def resolve_attribute(self, attribute: str) -> str | None:
        """Return the canonical attribute key, or None if there is no such attribute."""
        wanted = normalize_key(attribute)
        for key in self.attribute_keys:
            if normalize_key(key) == wanted:
                return key
        return None

    def value_text(self, product: str, attribute: str) -> str:
        """Display value of one cell. Both names must already be canonical."""
        score = self.scores[(product, attribute)]
        spec = next(spec for spec in self.layout.attribute_specs if spec.key == attribute)
        return spec.values_by_score[score]

    def total_score(self, product: str) -> int:
        return sum(self.scores[(product, key)] for key in self.attribute_keys)

    def optimal_product(self) -> str:
        """The product with the highest total score, recorded for later analysis."""
        return max(self.product_labels, key=self.total_score)

    def describe_products(self) -> str:
        return ", ".join(self.product_labels)

    def describe_attributes(self) -> str:
        directions = {spec.key: spec.direction for spec in self.layout.attribute_specs}
        return ", ".join(f"{key} ({directions[key]})" for key in self.attribute_keys)
