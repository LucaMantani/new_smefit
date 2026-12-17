"""Unit tests for smefit.coefficient_classes — how a report groups coefficients."""

import logging
from collections import Counter

import pytest

from smefit.coefficient_classes import (
    CoefficientClass,
    default_coefficient_classes,
    make_coefficient_class,
)
from smefit.latex_labels import default_latex_labels


def test_no_coefficient_is_in_two_built_in_classes():
    counts = Counter(n for names in default_coefficient_classes.values() for n in names)
    assert [name for name, count in counts.items() if count > 1] == []


def test_built_in_classes_cover_the_built_in_labels():
    """The two built-in tables describe the same operators: one added to the
    labels and not here would silently lose its arc in the spider plot."""
    classified = {n for names in default_coefficient_classes.values() for n in names}
    assert classified == set(default_latex_labels)


def test_built_in_class_of_a_coefficient():
    coefficient_class = make_coefficient_class()
    assert coefficient_class("OQQ1") == "4H"
    assert coefficient_class("OpD") == "B"
    assert coefficient_class("ONotAnOperator") is None


def test_group_keeps_class_order_and_puts_the_unclassified_last():
    grouped = make_coefficient_class().group(["OpD", "OX", "OtG", "OQQ1", "OpG"])
    assert grouped == [
        ("4H", ["OQQ1"]),
        ("2FB", ["OtG"]),
        ("B", ["OpG", "OpD"]),  # the class's own order, not the one given
        (None, ["OX"]),
    ]


def test_an_exception_moves_a_coefficient_out_of_its_built_in_class():
    coefficient_class = make_coefficient_class({"4H": ["O81qq"]})
    assert coefficient_class("O81qq") == "4H"
    assert coefficient_class("O11qq") == "2L2H"  # the rest of 2L2H stays
    assert coefficient_class.group(["O11qq", "O81qq", "OQQ1", "OQQ8"]) == [
        ("4H", ["OQQ1", "OQQ8", "O81qq"]),  # after the class's own
        ("2L2H", ["O11qq"]),
    ]


def test_an_exception_into_the_built_in_class_keeps_the_coefficient_in_place():
    coefficient_class = make_coefficient_class({"4H": ["OQQ1"]})
    assert coefficient_class.group(["OQQ8", "OQQ1"]) == [("4H", ["OQQ1", "OQQ8"])]


def test_a_new_class_is_drawn_after_the_built_in_ones():
    coefficient_class = make_coefficient_class({"Top": ["OtW", "OtG"], "New": ["OX"]})
    assert coefficient_class("OtG") == "Top"
    assert coefficient_class("OX") == "New"
    assert coefficient_class.group(["OX", "OtG", "OtW", "OpD", "OY"]) == [
        ("B", ["OpD"]),
        ("Top", ["OtW", "OtG"]),  # the runcard's order
        ("New", ["OX"]),
        (None, ["OY"]),
    ]


def test_a_class_everything_moved_out_of_is_dropped():
    coefficient_class = make_coefficient_class(
        {"New": list(default_coefficient_classes["4l"])}
    )
    assert coefficient_class.group(["Oll", "OpD"]) == [
        ("B", ["OpD"]),
        ("New", ["Oll"]),
    ]


def test_no_exceptions_is_the_built_in_classes():
    assert make_coefficient_class({}).group(["OpD", "OQQ1"]) == (
        make_coefficient_class().group(["OpD", "OQQ1"])
    )


def test_a_coefficient_listed_in_two_classes_is_refused():
    with pytest.raises(ValueError, match="'OtG' is in two classes, 'Top' and 'Glue'"):
        CoefficientClass({"Top": ["OtG"], "Glue": ["OtG"]})


def test_a_coefficient_moved_into_two_classes_is_refused():
    with pytest.raises(
        ValueError, match="'OtG' is moved into two classes, 'Top' and 'Glue'"
    ):
        make_coefficient_class({"Top": ["OtG"], "Glue": ["OtG"]})


def test_creating_a_class_is_logged_and_amending_one_is_not(caplog):
    """A misspelt built-in name creates a class too: the log is what shows it."""
    with caplog.at_level(logging.INFO, logger="smefit.coefficient_classes"):
        make_coefficient_class({"4H": ["O81qq"], "4h": ["O11qq"]})
    messages = [record.getMessage() for record in caplog.records]
    assert len(messages) == 1
    assert messages[0].startswith(
        "coefficient_classes: '4h' is not a built-in class (4H, 2L2H,"
    )
