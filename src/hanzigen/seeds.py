"""The seeds the program derives or fixes itself."""

import random

# The noise the glyphs of the training's score and previews start from: the same
# at every epoch and whatever the training seed, so that they can be compared.
SCORE_SEED = 2027


def derived_seed(seed: int, *parts: object) -> int:
    """A seed of its own for `parts`, the same every time.

    What an epoch draws comes from this, not from everything drawn before it, so a
    training that continues draws what an uninterrupted one would have.
    """
    return random.Random("/".join(map(str, (seed, *parts)))).getrandbits(63)
