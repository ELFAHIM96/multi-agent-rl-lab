"""Colours shared by every chart and animation, so they look like one system."""

# Categorical palette in a fixed, colour-vision-deficiency-checked order. Series take
# slots from the start and keep them: colour follows the entity, never its rank.
CATEGORICAL_COLORS = (
    "#257de0",  # blue
    "#f47230",  # orange
    "#00b894",  # aqua
    "#f2a600",  # yellow
    "#ee7fac",  # magenta
    "#008a17",  # green
    "#6a4ce2",  # violet
    "#ec4647",  # red
)
# Fills too light for a white label on top of them.
LIGHT_FILLS = frozenset({"#f2a600"})

SURFACE = "#ffffff"
INK = "#191919"
SECONDARY_INK = "#666666"
GRIDLINE = "#e7e7e7"
BASELINE = "#c2c2c2"
