from datetime import datetime, timezone, timedelta

import pytest

from app.tools.utils import repair_list_json, repair_dict_json, get_precise_label


# ---------------------------------------------------------------------------
# repair_list_json
# ---------------------------------------------------------------------------

class TestRepairListJson:
    def test_clean_json_array(self):
        assert repair_list_json('["a", "b", "c"]') == ["a", "b", "c"]

    def test_json_array_embedded_in_text(self):
        result = repair_list_json('Here is the list: ["x", "y"]!')
        assert result == ["x", "y"]

    def test_multiline_array(self):
        text = 'Result:\n[\n  "alpha",\n  "beta"\n]'
        assert repair_list_json(text) == ["alpha", "beta"]

    def test_no_array_returns_empty_list(self):
        assert repair_list_json("no brackets here") == []

    def test_invalid_json_returns_empty_list(self):
        assert repair_list_json("[invalid json}") == []

    def test_empty_array(self):
        assert repair_list_json("[]") == []

    def test_nested_array(self):
        assert repair_list_json('[[1, 2], [3, 4]]') == [[1, 2], [3, 4]]


# ---------------------------------------------------------------------------
# repair_dict_json
# ---------------------------------------------------------------------------

class TestRepairDictJson:
    def test_clean_json_object(self):
        assert repair_dict_json('{"key": "value"}') == {"key": "value"}

    def test_json_object_embedded_in_text(self):
        result = repair_dict_json('Result: {"name": "Alice", "age": 30}')
        assert result == {"name": "Alice", "age": 30}

    def test_multiline_object(self):
        text = '{\n  "a": 1,\n  "b": 2\n}'
        assert repair_dict_json(text) == {"a": 1, "b": 2}

    def test_no_object_returns_empty_dict(self):
        assert repair_dict_json("no braces here") == {}

    def test_invalid_json_returns_empty_dict(self):
        assert repair_dict_json("{invalid: json}") == {}

    def test_empty_object(self):
        assert repair_dict_json("{}") == {}

    def test_nested_object(self):
        result = repair_dict_json('{"outer": {"inner": 42}}')
        assert result == {"outer": {"inner": 42}}


# ---------------------------------------------------------------------------
# get_precise_label
# ---------------------------------------------------------------------------

def _ago(seconds: int) -> datetime:
    """Return a timezone-aware datetime `seconds` in the past."""
    return datetime.now(timezone.utc) - timedelta(seconds=seconds)


class TestGetPreciseLabel:
    def test_just_now(self):
        assert get_precise_label(_ago(30)) == "just now"

    def test_minutes_ago(self):
        assert get_precise_label(_ago(90)) == "1 minutes ago"
        assert get_precise_label(_ago(3599)) == "59 minutes ago"

    def test_hours_ago(self):
        assert get_precise_label(_ago(3600)) == "1 hours ago"
        assert get_precise_label(_ago(7200)) == "2 hours ago"

    def test_yesterday(self):
        assert get_precise_label(_ago(86400)) == "yesterday"
        assert get_precise_label(_ago(172799)) == "yesterday"

    def test_days_ago(self):
        assert get_precise_label(_ago(172800)) == "2 days ago"
        assert get_precise_label(_ago(604799)) == "6 days ago"

    def test_weeks_ago(self):
        assert get_precise_label(_ago(604800)) == "1 weeks ago"
        assert get_precise_label(_ago(2591999)) == "4 weeks ago"

    def test_months_ago(self):
        assert get_precise_label(_ago(2592000)) == "1 months ago"
        assert get_precise_label(_ago(28512000)) == "11 months ago"  # 11 * 2_592_000

    def test_years_ago(self):
        assert get_precise_label(_ago(31536000)) == "1 years ago"
        assert get_precise_label(_ago(63072000)) == "2 years ago"
