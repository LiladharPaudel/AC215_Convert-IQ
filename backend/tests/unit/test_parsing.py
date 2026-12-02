"""Unit tests for app/parsing.py: file formats, error messages and limits."""

import json

import numpy as np
import pytest

from app.parsing import MAX_CYCLES, WIDTH, ParseError, parse_episode, to_phases


def _row(start=0.0):
    return [start + i for i in range(WIDTH)]


def _csv(*rows, header=None):
    lines = [",".join(header)] if header else []
    lines += [",".join(str(v) for v in r) for r in rows]
    return "\n".join(lines).encode()


# ---- supported formats ----

def test_json_list_of_records():
    raw = json.dumps([{"mea_value": _row()}, {"mea_value": _row(1)}]).encode()
    arr = parse_episode("ep.json", raw)
    assert arr.shape == (2, WIDTH)
    assert arr[1, 0] == 1.0


def test_json_plain_list_of_lists():
    raw = json.dumps([_row(), _row()]).encode()
    assert parse_episode("ep.json", raw).shape == (2, WIDTH)


def test_json_dict_with_records_key():
    raw = json.dumps({"records": [{"mea_value": _row()}]}).encode()
    assert parse_episode("ep.json", raw).shape == (1, WIDTH)


def test_csv_skips_header_and_blank_lines():
    raw = _csv(_row(), _row(), header=[f"v{i}" for i in range(WIDTH)]) + b"\n\n"
    assert parse_episode("ep.csv", raw).shape == (2, WIDTH)


def test_txt_is_read_as_csv_and_bom_is_ignored():
    raw = b"\xef\xbb\xbf" + _csv(_row())
    assert parse_episode("EP.TXT", raw).shape == (1, WIDTH)


def test_long_episode_is_capped_at_max_cycles():
    raw = json.dumps([_row()] * (MAX_CYCLES + 5)).encode()
    assert parse_episode("ep.json", raw).shape == (MAX_CYCLES, WIDTH)


# ---- errors ----

def test_unsupported_file_type():
    with pytest.raises(ParseError, match="Unsupported file type"):
        parse_episode("photo.png", b"xx")


def test_invalid_json():
    with pytest.raises(ParseError, match="Invalid JSON"):
        parse_episode("ep.json", b"[{not json")


def test_json_that_is_not_a_list():
    with pytest.raises(ParseError, match="Expected a JSON list"):
        parse_episode("ep.json", b"42")


@pytest.mark.parametrize("raw", [b"[]", b'{"other": 1}', b"only,a,header\n"])
def test_no_records(raw):
    name = "ep.csv" if b"," in raw else "ep.json"
    with pytest.raises(ParseError, match="no cycle records"):
        parse_episode(name, raw)


def test_wrong_record_length_names_the_length():
    raw = json.dumps([{"mea_value": [1, 2, 3]}]).encode()
    with pytest.raises(ParseError, match=r"\[3\]"):
        parse_episode("ep.json", raw)


def test_non_finite_values_rejected():
    raw = _csv(_row()[:-1] + ["nan"])
    with pytest.raises(ParseError, match="non-numeric or infinite"):
        parse_episode("ep.csv", raw)


# ---- helper ----

def test_to_phases_is_phase_major():
    phases = to_phases(np.arange(WIDTH, dtype=float))
    assert phases.shape == (3, 20)
    assert phases[1, 0] == 20.0 and phases[2, 19] == 59.0