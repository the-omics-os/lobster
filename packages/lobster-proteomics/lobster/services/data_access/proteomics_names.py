"""Name de-duplication for the proteomics parsers.

Four parsers make index or sample names unique the same way: the first occurrence
stays bare, later ones get ``_1``, ``_2``, and so on.
"""

from typing import Dict, List


def make_unique(names: List[str]) -> List[str]:
    """Append ``_N`` to repeated names, leaving the first occurrence bare.

    The suffix is a plain counter, so a name that already ends in ``_1`` can collide
    with a generated one. Parsers have always behaved that way; changing it would
    rename samples, so it is not done here.

    Args:
        names: Names that may repeat.

    Returns:
        List[str]: One name per input, in order.
    """
    seen: Dict[str, int] = {}
    unique_names: List[str] = []
    for name in names:
        if name in seen:
            seen[name] += 1
            unique_names.append(f"{name}_{seen[name]}")
        else:
            seen[name] = 0
            unique_names.append(name)
    return unique_names
