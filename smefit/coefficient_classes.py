"""
smefit.coefficient_classes.py

Which class of operators a Wilson coefficient belongs to, for reports that
group coefficients (the ring of the spider plot). :func:`make_coefficient_class`
holds the whole policy: the built-in :data:`default_coefficient_classes`, with
the exceptions a runcard's ``coefficient_classes`` key makes to them; a
coefficient in none of them belongs to no class. It backs the
``coefficient_class`` resource (``smefitConfig.produce_coefficient_class``),
which is what report figures take.

The runcard key amends the built-in classes rather than replacing them, so a
class name in it means the built-in class of that name: ``4H: [O81qq]`` moves
``O81qq`` out of ``2L2H``, its built-in class, into ``4H``.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

log = logging.getLogger(__name__)

# The built-in classes, in the order a report draws them, each listing its
# coefficients in the order they are drawn within it
default_coefficient_classes: dict[str, tuple[str, ...]] = {
    # four heavy quarks
    "4H": (
        "OQQ1",
        "OQQ8",
        "OQt1",
        "OQt8",
        "OQb1",
        "OQb8",
        "Ott1",
        "Obb",
        "Otb1",
        "Otb8",
        "OQtQb1",
        "OQtQb8",
    ),
    # two light, two heavy quarks
    "2L2H": (
        "O81qq",
        "O11qq",
        "O83qq",
        "O13qq",
        "O8qt",
        "O1qt",
        "O8ut",
        "O1ut",
        "O8qu",
        "O1qu",
        "O8dt",
        "O1dt",
        "O8qd",
        "O1qd",
    ),
    # two fermions and bosons
    "2FB": (
        "Ocp",
        "Obp",
        "Otp",
        "Omup",
        "Otap",
        "OtG",
        "OtW",
        "OtZ",
        "OtB",
        "ObW",
        "O3pq",
        "O3pQ3",
        "OpqMi",
        "OpQM",
        "Opqi",
        "OpQ",
        "Opui",
        "Opdi",
        "Opt",
        "Optb",
        "Opl1",
        "Opl2",
        "Opl3",
        "Opl",
        "O3pl1",
        "O3pl2",
        "O3pl3",
        "O3pl",
        "Ope",
        "Opmu",
        "Opta",
    ),
    # two leptons, two heavy quarks
    "2l2Q": (
        "OQl1M",
        "OQl2M",
        "OQl3M",
        "OQlM",
        "OQl13",
        "OQl23",
        "OQl33",
        "OQl3",
        "OQe",
        "OQmu",
        "OQta",
        "Otl1",
        "Otl2",
        "Otl3",
        "Otl",
        "Ote",
        "Otmu",
        "Otta",
        "Oeb",
        "Omub",
        "Otab",
        "Ol1b",
        "Ol2b",
        "Ol3b",
    ),
    # two leptons, two light quarks
    "2l2q": (
        "Oql1M",
        "Oql2M",
        "Oql3M",
        "OqlM",
        "Oql13",
        "Oql23",
        "Oql33",
        "Oql3",
        "Oqe",
        "Oqmu",
        "Oqta",
        "Ol1u",
        "Ol2u",
        "Ol3u",
        "Olu",
        "Ol1d",
        "Ol2d",
        "Ol3d",
        "Old",
        "Oeu",
        "Omuu",
        "Otau",
        "Oed",
        "Omud",
        "Otad",
    ),
    # four leptons
    "4l": (
        "Oll",
        "Ollprime",
        "Oee",
        "Ole",
        "Oll1221",
        "Oll1111",
        "Oll2222",
        "Oll2233",
        "Oll3333",
        "Oll1122",
        "Oll1133",
        "Oll1331",
        "Oll2332",
        "Ole1111",
        "Ole2222",
        "Ole2233",
        "Ole3322",
        "Ole3333",
        "Ole1122",
        "Ole1133",
        "Ole2211",
        "Ole3311",
        "Oee1111",
        "Oee2222",
        "Oee2233",
        "Oee3333",
        "Oee1122",
        "Oee1133",
    ),
    # purely bosonic
    "B": (
        "Op",
        "OpG",
        "OpGtil",
        "OpB",
        "OpBtil",
        "OpW",
        "OpWtil",
        "OpWB",
        "OpWBtil",
        "OWWW",
        "OWWWtil",
        "OpBox",
        "OpD",
        "OG",
        "OGtil",
    ),
}


class CoefficientClass:
    """The class of each coefficient, and the order a report draws them in.

    Called with a coefficient name, returns its class, or None when it has
    none. Build it with :func:`make_coefficient_class`.

    Raises
    ------
    ValueError
        If a coefficient is listed in more than one class.
    """

    def __init__(self, members: Mapping[str, Sequence[str]]) -> None:
        # class -> its coefficients, both in drawing order
        self._members = {
            cls: list(dict.fromkeys(names)) for cls, names in members.items() if names
        }
        self._class_of: dict[str, str] = {}
        for cls, names in self._members.items():
            for name in names:
                if name in self._class_of:
                    raise ValueError(
                        f"'{name}' is in two classes, '{self._class_of[name]}' "
                        f"and '{cls}': a coefficient belongs to one class only."
                    )
                self._class_of[name] = cls

    def __call__(self, name: str) -> str | None:
        return self._class_of.get(name)

    def group(self, names: Iterable[str]) -> list[tuple[str | None, list[str]]]:
        """*names* split by class, as ``(class, its names)`` pairs.

        Classes in drawing order, those with none of *names* left out; within
        one, the names in its drawing order. The names in no class come last,
        in the order given, under ``None``.
        """
        names = list(dict.fromkeys(names))
        wanted = set(names)
        grouped: list[tuple[str | None, list[str]]] = [
            (cls, [name for name in members if name in wanted])
            for cls, members in self._members.items()
        ]
        grouped = [(cls, kept) for cls, kept in grouped if kept]
        unclassified = [name for name in names if name not in self._class_of]
        if unclassified:
            grouped.append((None, unclassified))
        return grouped


def moved_coefficients(exceptions: Mapping[str, Sequence[str]]) -> dict[str, str]:
    """The class each coefficient listed in ``exceptions`` is moved into.

    Raises
    ------
    ValueError
        If ``exceptions`` moves a coefficient into two classes.
    """
    moved_to: dict[str, str] = {}
    for cls, names in exceptions.items():
        for name in names:
            if moved_to.setdefault(name, cls) != cls:
                raise ValueError(
                    f"'{name}' is moved into two classes, '{moved_to[name]}' "
                    f"and '{cls}': a coefficient belongs to one class only."
                )
    return moved_to


def make_coefficient_class(
    exceptions: Mapping[str, Sequence[str]] | None = None,
) -> CoefficientClass:
    """Build the classification of coefficients a report uses.

    Parameters
    ----------
    exceptions : Mapping[str, Sequence[str]], optional
        The parsed ``coefficient_classes`` runcard key: per class, the
        coefficients moved into it, from their built-in class or from none.
        A moved coefficient is drawn after the class's own, in the order
        listed; one listed under the class it is already in stays where it
        is. A class the built-in ones do not have is created, and drawn after
        them, in order of first appearance; that is logged, since a misspelt
        built-in name creates a class too. A class every coefficient was
        moved out of is no longer drawn.

    Returns
    -------
    CoefficientClass
        Maps a coefficient name to its class, and groups names by class.

    Raises
    ------
    ValueError
        If ``exceptions`` moves a coefficient into two classes.
    """
    exceptions = exceptions or {}
    moved_to = moved_coefficients(exceptions)

    members: dict[str, list[str]] = {
        cls: [name for name in names if moved_to.get(name, cls) == cls]
        for cls, names in default_coefficient_classes.items()
    }
    for cls, names in exceptions.items():
        if cls not in members:
            log.info(
                "coefficient_classes: '%s' is not a built-in class (%s), "
                "creating it.",
                cls,
                ", ".join(default_coefficient_classes),
            )
        own = members.setdefault(cls, [])
        own.extend(name for name in names if name not in own)
    return CoefficientClass(members)
