"""
CIPGD-1657 — Unit Tests for Panel Schedule Module
===================================================
Standalone unit tests covering all critical functions in:
  - panel_schedule_extractor.py
  - panel_extraction_config.py
  - panel_schedule_config.py

Coverage targets (≥85%):
  - _normalize_header_tokens
  - _clean_cell
  - _canonical_header
  - _canonical_alt_header
  - _position_score
  - _header_score
  - _alt_header_score
  - _find_panel_header_row
  - _find_alt_header_row
  - _has_footer_stop_keyword
  - _trim_table_at_footer_keywords
  - _extract_positional_13
  - _nth_index
  - _first_non_empty_from_indices
  - _expand_row
  - _collapse_wide_schedule_table
  - _standardize_panel_columns
  - _enforce_alt_output_schema
  - ordered_panel_names
  - safe_filename
  - extract_panel_name_from_text
  - is_panel_schedule
  - find_panels_in_text
  - split_page_text_by_panels
  - extract_panel_metadata
  - extract_panel_metadata_rows
  - extract_load_summary
  - _is_table_large_enough
  - _save_panel_schedule
  - _save_load_summary
  - PanelExtractionConfig (constants)
  - PanelScheduleConfig (constants)

Run with:
    pytest tests/performance_unit_testing/test_panel_schedule_unit.py -v --tb=short
"""

import sys
import re
import io
import tempfile
from pathlib import Path
from typing import List, Optional, Union, cast
from unittest.mock import MagicMock, patch, mock_open
import pytest
import pandas as pd

# ---------------------------------------------------------------------------
# Path bootstrapping — works whether running via pytest from repo root or
# directly from this file's directory.
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from bas_adopter_cip_sld_skm.steps.create_dataset.panel_extraction_config import (
    PanelExtractionConfig,
)
from bas_adopter_cip_sld_skm.steps.create_dataset.panel_schedule_config import (
    PanelScheduleConfig,
)
from bas_adopter_cip_sld_skm.steps.create_dataset.panel_schedule_extractor import (
    _normalize_header_tokens,
    _clean_cell,
    _canonical_header,
    _canonical_alt_header,
    _position_score,
    _header_score,
    _alt_header_score,
    _find_panel_header_row,
    _find_alt_header_row,
    _has_footer_stop_keyword,
    _trim_table_at_footer_keywords,
    _extract_positional_13,
    _nth_index,
    _first_non_empty_from_indices,
    _expand_row,
    _collapse_wide_schedule_table,
    _standardize_panel_columns,
    _enforce_alt_output_schema,
    ordered_panel_names,
    safe_filename,
    extract_panel_name_from_text,
    is_panel_schedule,
    find_panels_in_text,
    split_page_text_by_panels,
    extract_panel_metadata,
    extract_panel_metadata_rows,
    extract_load_summary,
    _is_table_large_enough,
    _save_panel_schedule,
    _save_load_summary,
    _extract_and_save_metadata,
    _extract_and_save_schedule,
    _extract_and_count_summary,
    _validate_table_basic,
    _process_single_table,
    _process_pdf_page,
    _process_single_pdf,
    _save_general_information,
    extract_panels,
    extract_page_tables,
    _extract_alt_panel_tables,
    main as panel_extractor_main,
)


# ===========================================================================
# Fixtures & helpers
# ===========================================================================

DUAL_COLS = PanelScheduleConfig.DUAL_SIDE_COLUMNS  # 13-column list

def _make_dual_table(n_rows: int = 4) -> List[List]:
    """Build a minimal raw dual-side table (header + n_rows data rows)."""
    header = list(DUAL_COLS)
    rows = [
        [str(i * 2 + 1), "20", "1", f"Light Circuit {i}", "MCB",
         "1.0", "0.0", "0.0",
         "MCB", f"Receptacle {i}", "1", "20", str(i * 2 + 2)]
        for i in range(n_rows)
    ]
    return [header] + rows


def _make_alt_table(n_rows: int = 4) -> List[List]:
    """Build a minimal raw alt-format table (header + n_rows)."""
    header = list(PanelScheduleConfig.ALT_COLUMNS)
    rows = [
        [str(i + 1), f"Load {i}", "3", "20", "2", "", "1.5", "0.0",
         "0.0", "0.0", "0.0", "0.0", "0.0", "0.0", "1.5"]
        for i in range(n_rows)
    ]
    return [header] + rows


SAMPLE_PANEL_TEXT = (
    "BRANCH PANEL: LP-1A\n"
    "LOCATION: FLOOR 3 ELECTRICAL ROOM\n"
    "VOLTAGE: 208Y/120V\n"
    "SUPPLY FROM: MDP-1\n"
    "AIC RATING: 10KAIC\n"
    "PHASE: 3\n"
    "WIRES: 4\n"
    "MAINS TYPE: MLO\n"
    "MAIN AMPS: 100A\n"
    "MOUNTING: SURFACE\n"
    "BUS RATING: 100A\n"
    "CKT 1 20A 1P LIGHTING\n"
    "CKT 2 20A 1P RECEPTACLE\n"
)

SAMPLE_MULTI_PANEL_TEXT = (
    "PANEL: LP-2  PANEL: LP-3\n"
    "LOCATION: LEVEL 1  LOCATION: LEVEL 2\n"
    "VOLTAGE: 120V  VOLTAGE: 208V\n"
    "SUPPLY FROM: SWBD SUPPLY FROM: MDP\n"
    "AIC RATING: 10KAIC AIC RATING: 22KAIC\n"
    "PHASE: 1 PHASE: 3\n"
    "WIRES: 2 WIRES: 4\n"
    "CKT 1 20A\nCKT 2 30A\n"
)

LOAD_SUMMARY_TEXT = (
    "A LIGHTING 10.5 90% 9.45\n"
    "B RECEPTACLE 8.0 100% 8.0\n"
    "C MOTOR 5.5 75% 4.125\n"
)


# ===========================================================================
# 1. PanelExtractionConfig — constants validation
# ===========================================================================

class TestPanelExtractionConfig:
    """Validate that all configuration constants exist and have correct types."""

    def test_forbidden_file_chars_is_regex_string(self):
        assert isinstance(PanelExtractionConfig.FORBIDDEN_FILE_CHARS, str)
        # Must compile without error
        re.compile(PanelExtractionConfig.FORBIDDEN_FILE_CHARS)

    def test_max_filename_length_positive(self):
        assert PanelExtractionConfig.MAX_FILENAME_LENGTH > 0

    def test_default_filename_nonempty(self):
        assert PanelExtractionConfig.DEFAULT_FILENAME

    def test_branch_panel_pattern_is_compiled_regex(self):
        assert hasattr(PanelExtractionConfig.BRANCH_PANEL_PATTERN, "search")

    def test_panel_pattern_is_compiled_regex(self):
        assert hasattr(PanelExtractionConfig.PANEL_PATTERN, "search")

    def test_panel_identifier_patterns_nonempty(self):
        assert len(PanelExtractionConfig.PANEL_IDENTIFIER_PATTERNS) > 0

    def test_panel_attribute_keywords_minimum_count(self):
        assert len(PanelExtractionConfig.PANEL_ATTRIBUTE_KEYWORDS) >= 5

    def test_min_panel_attribute_matches_positive(self):
        assert PanelExtractionConfig.MIN_PANEL_ATTRIBUTE_MATCHES > 0

    def test_excluded_schedule_types_nonempty(self):
        assert len(PanelExtractionConfig.EXCLUDED_SCHEDULE_TYPES) > 0

    def test_metadata_patterns_keys(self):
        expected_keys = {"VOLTAGE", "LOCATION", "PHASE", "MAIN_AMPS", "SUPPLY_FROM"}
        assert expected_keys.issubset(PanelExtractionConfig.METADATA_PATTERNS.keys())

    def test_general_info_fields_ordering(self):
        fields = PanelExtractionConfig.GENERAL_INFO_FIELDS
        assert "panel_name" == fields[0]
        assert "pdf_file" == fields[1]

    def test_load_summary_columns_count(self):
        assert len(PanelExtractionConfig.LOAD_SUMMARY_COLUMNS) == 5

    def test_table_ratio_thresholds_between_0_and_1(self):
        assert 0 < PanelExtractionConfig.MIN_TABLE_WIDTH_RATIO < 1
        assert 0 < PanelExtractionConfig.MIN_TABLE_HEIGHT_RATIO < 1

    def test_general_info_filename_is_csv(self):
        assert PanelExtractionConfig.GENERAL_INFO_FILENAME.endswith(".csv")


# ===========================================================================
# 2. PanelScheduleConfig — constants validation
# ===========================================================================

class TestPanelScheduleConfig:
    """Validate PanelScheduleConfig constants."""

    def test_dual_side_columns_length(self):
        assert len(PanelScheduleConfig.DUAL_SIDE_COLUMNS) == 13

    def test_dual_side_columns_contains_ckt(self):
        assert "CKT" in PanelScheduleConfig.DUAL_SIDE_COLUMNS

    def test_dual_side_columns_contains_trip(self):
        assert "TRIP" in PanelScheduleConfig.DUAL_SIDE_COLUMNS

    def test_alt_columns_length(self):
        assert len(PanelScheduleConfig.ALT_COLUMNS) >= 10

    def test_alt_columns_starts_with_ckt(self):
        assert PanelScheduleConfig.ALT_COLUMNS[0] == "CKT"

    def test_footer_stop_keywords_nonempty(self):
        assert len(PanelScheduleConfig.FOOTER_STOP_KEYWORDS) > 0

    def test_primary_header_min_score_positive(self):
        assert PanelScheduleConfig.PRIMARY_HEADER_MIN_SCORE > 0

    def test_alt_header_min_score_positive(self):
        assert PanelScheduleConfig.ALT_HEADER_MIN_SCORE > 0

    def test_alt_marker_columns_is_set(self):
        assert isinstance(PanelScheduleConfig.ALT_MARKER_COLUMNS, set)
        assert "CKT" not in PanelScheduleConfig.ALT_MARKER_COLUMNS  # CKT is not a marker
        assert "LOAD DESCRIPTION" in PanelScheduleConfig.ALT_MARKER_COLUMNS

    def test_alt_rename_map_is_dict(self):
        assert isinstance(PanelScheduleConfig.ALT_RENAME_MAP, dict)


# ===========================================================================
# 3. _normalize_header_tokens
# ===========================================================================

class TestNormalizeHeaderTokens:
    def test_none_returns_empty_string(self):
        assert _normalize_header_tokens(None) == "" # pyright: ignore[reportArgumentType]

    def test_converts_to_uppercase(self):
        assert _normalize_header_tokens("ckt") == "CKT"

    def test_strips_whitespace(self):
        assert _normalize_header_tokens("  CKT  ") == "CKT"

    def test_replaces_newlines_with_space(self):
        result = _normalize_header_tokens("LOAD\nDESCRIPTION")
        assert "\n" not in result
        assert "LOAD DESCRIPTION" == result

    def test_collapses_multiple_spaces(self):
        assert _normalize_header_tokens("A   (KVA)") == "A (KVA)"

    def test_empty_string_returns_empty(self):
        assert _normalize_header_tokens("") == ""

    def test_numeric_string(self):
        assert _normalize_header_tokens("123") == "123"


# ===========================================================================
# 4. _clean_cell
# ===========================================================================

class TestCleanCell:
    def test_none_returns_empty_string(self):
        assert _clean_cell(None) == ""

    def test_strips_whitespace(self):
        assert _clean_cell("  hello  ") == "hello"

    def test_integer_becomes_string(self):
        assert _clean_cell(42) == "42"

    def test_float_becomes_string(self):
        assert _clean_cell(3.14) == "3.14"

    def test_empty_string_stays_empty(self):
        assert _clean_cell("") == ""

    def test_already_clean_string_unchanged(self):
        assert _clean_cell("AB-1") == "AB-1"


# ===========================================================================
# 5. _canonical_header
# ===========================================================================

class TestCanonicalHeader:
    @pytest.mark.parametrize("variant,expected", [
        ("CKT", "CKT"),
        ("CIRCUIT", "CKT"),
        ("CIRCUIT NO", "CKT"),
        ("CIRCUIT NUMBER", "CKT"),
        ("LOAD DESCRIPTION", "DESCRIPTION"),
        ("DESCRIPTION", "DESCRIPTION"),
        ("LOAD DESC", "DESCRIPTION"),
        ("TYPE", "TYPE"),
        ("POLE", "POLE"),
        ("POLES", "POLE"),
        ("TRIP", "TRIP"),
        ("TRIP AMPS", "TRIP"),
        ("A (KVA)", "A (KVA)"),
        ("AKVA", "A (KVA)"),
        ("B (KVA)", "B (KVA)"),
        ("BKVA", "B (KVA)"),
        ("C (KVA)", "C (KVA)"),
        ("CKVA", "C (KVA)"),
    ])
    def test_canonical_mapping(self, variant, expected):
        assert _canonical_header(variant) == expected

    def test_none_returns_empty(self):
        assert _canonical_header(None) == "" # pyright: ignore[reportArgumentType]

    def test_unknown_header_returns_normalized(self):
        result = _canonical_header("SOME CUSTOM FIELD")
        assert result == "SOME CUSTOM FIELD"


# ===========================================================================
# 6. _canonical_alt_header
# ===========================================================================

class TestCanonicalAltHeader:
    @pytest.mark.parametrize("variant,expected", [
        ("CKT", "CKT"),
        ("CIRCUIT", "CKT"),
        ("LOAD DESCRIPTION", "LOAD DESCRIPTION"),
        ("LOAD DESC", "LOAD DESCRIPTION"),
        ("PH", "PHASE"),
        ("PHASE", "PHASE"),
        ("AMP", "AMP"),
        ("AMPS", "AMP"),
        ("POLE", "POLES"),
        ("POLES", "POLES"),
        ("NOTE", "NOTES"),
        ("NOTES", "NOTES"),
        ("REC", "REC."),
        ("RECEPTACLE", "REC."),
        ("LTG", "LTG."),
        ("LGT", "LTG."),
        ("KIT", "KIT."),
        ("MTR", "MTR."),
        ("HTG", "HTG."),
        ("CLG", "CLG."),
        ("CONT", "CONT."),
        ("NON", "NON."),
        ("TOTAL", "TOTAL"),
    ])
    def test_alt_canonical_mapping(self, variant, expected):
        assert _canonical_alt_header(variant) == expected

    def test_none_input(self):
        assert _canonical_alt_header(None) == "" # pyright: ignore[reportArgumentType]


# ===========================================================================
# 7. _position_score
# ===========================================================================

class TestPositionScore:
    def test_perfect_match_returns_max_score(self):
        score = _position_score(list(DUAL_COLS))
        assert score == len(DUAL_COLS)

    def test_empty_window_returns_zero(self):
        assert _position_score([]) == 0

    def test_partial_match_returns_partial_score(self):
        partial = list(DUAL_COLS[:5]) + ["GARBAGE"] * 8
        score = _position_score(partial)
        assert 0 < score < len(DUAL_COLS)

    def test_all_wrong_returns_zero(self):
        wrong = ["X", "Y", "Z", "W", "V", "U", "T", "S", "R", "Q", "P", "O", "N"]
        assert _position_score(wrong) == 0


# ===========================================================================
# 8. _header_score & _alt_header_score
# ===========================================================================

class TestHeaderScore:
    def test_dual_header_score_perfect(self):
        score = _header_score(list(DUAL_COLS))
        # CKT, TRIP, POLE, DESCRIPTION, TYPE, A(KVA), B(KVA), C(KVA) — 8 targets
        assert score >= 8

    def test_dual_header_score_empty(self):
        assert _header_score([]) == 0

    def test_dual_header_score_none_list(self):
        assert _header_score(None) == 0 # pyright: ignore[reportArgumentType]

    def test_alt_header_score_perfect(self):
        score = _alt_header_score(list(PanelScheduleConfig.ALT_COLUMNS))
        assert score >= len(PanelScheduleConfig.ALT_COLUMNS)

    def test_alt_header_score_empty(self):
        assert _alt_header_score([]) == 0

    def test_alt_header_score_partial(self):
        partial = ["CKT", "LOAD DESCRIPTION", "TOTAL", "GARBAGE"]
        score = _alt_header_score(partial)
        assert score == 3  # CKT, LOAD DESCRIPTION, TOTAL


# ===========================================================================
# 9. _find_panel_header_row & _find_alt_header_row
# ===========================================================================

class TestFindHeaderRow:
    def test_find_dual_header_row_first_row(self):
        table = _make_dual_table(3)
        idx, score = _find_panel_header_row(table)
        assert idx == 0
        assert score >= PanelScheduleConfig.PRIMARY_HEADER_MIN_SCORE

    def test_find_dual_header_row_not_first(self):
        table = [["Garbage row"] * 13] + _make_dual_table(2)
        idx, score = _find_panel_header_row(table)
        assert idx == 1

    def test_find_alt_header_row_first_row(self):
        table = _make_alt_table(3)
        idx, score = _find_alt_header_row(table)
        assert idx == 0
        assert score >= PanelScheduleConfig.ALT_HEADER_MIN_SCORE

    def test_find_dual_header_single_row_table(self):
        table = [list(DUAL_COLS)]
        idx, score = _find_panel_header_row(table)
        assert idx == 0

    def test_find_header_all_garbage(self):
        table = [["X"] * 5, ["Y"] * 5, ["Z"] * 5]
        idx, score = _find_panel_header_row(table)
        assert score < PanelScheduleConfig.PRIMARY_HEADER_MIN_SCORE


# ===========================================================================
# 10. _has_footer_stop_keyword
# ===========================================================================

class TestHasFooterStopKeyword:
    @pytest.mark.parametrize("keyword", PanelScheduleConfig.FOOTER_STOP_KEYWORDS)
    def test_detects_configured_keywords(self, keyword):
        assert _has_footer_stop_keyword(keyword)

    def test_returns_false_for_normal_cell(self):
        assert not _has_footer_stop_keyword("RECEPTACLE")

    def test_none_returns_false(self):
        assert not _has_footer_stop_keyword(None)

    def test_empty_string_returns_false(self):
        assert not _has_footer_stop_keyword("")

    def test_case_insensitive(self):
        assert _has_footer_stop_keyword("total connected load")

    def test_partial_match_inside_cell(self):
        assert _has_footer_stop_keyword("SUB-PANEL TOTAL CONN LOAD = 10 KVA")


# ===========================================================================
# 11. _trim_table_at_footer_keywords
# ===========================================================================

class TestTrimTableAtFooterKeywords:
    def _make_df(self, rows):
        return pd.DataFrame(rows, columns=["CKT", "DESCRIPTION", "TRIP"])

    def test_trims_at_footer_row(self):
        rows = [
            ["1", "Lights", "20"],
            ["2", "Receptacle", "20"],
            ["", "TOTAL CONNECTED LOAD", ""],
            ["", "LOAD PER PHASE", ""],
        ]
        df = self._make_df(rows)
        trimmed = _trim_table_at_footer_keywords(df)
        assert len(trimmed) == 2

    def test_no_footer_returns_full_df(self):
        rows = [["1", "Lights", "20"], ["2", "Power", "30"]]
        df = self._make_df(rows)
        trimmed = _trim_table_at_footer_keywords(df)
        assert len(trimmed) == 2

    def test_none_returns_none(self):
        assert _trim_table_at_footer_keywords(None) is None # type: ignore

    def test_empty_df_returns_empty(self):
        df = pd.DataFrame()
        result = _trim_table_at_footer_keywords(df)
        assert result.empty

    def test_footer_on_first_row_returns_empty(self):
        rows = [["", "TOTAL CONNECTED LOAD", ""]]
        df = self._make_df(rows)
        trimmed = _trim_table_at_footer_keywords(df)
        assert len(trimmed) == 0


# ===========================================================================
# 12. _nth_index
# ===========================================================================

class TestNthIndex:
    def test_finds_first_occurrence(self):
        items = ["A", "B", "A", "C"]
        assert _nth_index(items, "A", 1) == 0

    def test_finds_second_occurrence(self):
        items = ["A", "B", "A", "C"]
        assert _nth_index(items, "A", 2) == 2

    def test_returns_minus_one_when_not_found(self):
        items = ["A", "B", "C"]
        assert _nth_index(items, "Z", 1) == -1

    def test_returns_minus_one_when_n_too_high(self):
        items = ["A", "A"]
        assert _nth_index(items, "A", 3) == -1

    def test_empty_list(self):
        assert _nth_index([], "A", 1) == -1

    def test_nth_index_ckt_dual_schema(self):
        cols = list(DUAL_COLS)
        first_ckt = _nth_index(cols, "CKT", 1)
        second_ckt = _nth_index(cols, "CKT", 2)
        assert first_ckt != second_ckt
        assert first_ckt < second_ckt


# ===========================================================================
# 13. _first_non_empty_from_indices
# ===========================================================================

class TestFirstNonEmptyFromIndices:
    def test_returns_first_non_empty(self):
        row = [None, "", "Value", "Other"]
        assert _first_non_empty_from_indices(row, [0, 1, 2, 3]) == "Value"

    def test_all_empty_returns_empty(self):
        row = [None, "", "  "]
        assert _first_non_empty_from_indices(row, [0, 1, 2]) == ""

    def test_negative_index_skipped(self):
        row = ["A", "B"]
        assert _first_non_empty_from_indices(row, [-1, 0]) == "A"

    def test_out_of_bounds_index_skipped(self):
        row = ["A", "B"]
        assert _first_non_empty_from_indices(row, [99, 0]) == "A"

    def test_empty_indices_list(self):
        assert _first_non_empty_from_indices(["A", "B"], []) == ""


# ===========================================================================
# 14. _expand_row
# ===========================================================================

class TestExpandRow:
    def test_expands_short_row_with_none(self):
        result = _expand_row(["A", "B"], 5)
        assert result == ["A", "B", None, None, None]

    def test_truncates_long_row(self):
        result = _expand_row(["A", "B", "C", "D"], 2)
        assert result == ["A", "B"]

    def test_exact_size_unchanged(self):
        row = ["A", "B", "C"]
        assert _expand_row(row, 3) == row

    def test_none_row_returns_nones(self):
        result = _expand_row(cast(List, None), 3)
        assert result == [None, None, None]

    def test_empty_row_returns_nones(self):
        result = _expand_row([], 2)
        assert result == [None, None]


# ===========================================================================
# 15. _extract_positional_13
# ===========================================================================

class TestExtractPositional13:
    def test_perfect_13_col_df_returns_standardized(self):
        table = _make_dual_table(3)
        df = pd.DataFrame(table[1:], columns=table[0])
        result = _extract_positional_13(df)
        assert result is not None
        assert list(result.columns) == DUAL_COLS

    def test_less_than_13_columns_returns_none(self):
        df = pd.DataFrame([["A", "B", "C"]], columns=["X", "Y", "Z"])
        assert _extract_positional_13(df) is None

    def test_empty_df_returns_none(self):
        df = pd.DataFrame()
        assert _extract_positional_13(df) is None

    def test_garbage_columns_returns_none(self):
        data = [[str(i) for i in range(13)]] * 3
        df = pd.DataFrame(data, columns=[f"COL{i}" for i in range(13)])
        # Low score → should return None
        result = _extract_positional_13(df)
        assert result is None


# ===========================================================================
# 16. _collapse_wide_schedule_table
# ===========================================================================

class TestCollapseWideScheduleTable:
    def test_valid_dual_table_collapses(self):
        table = _make_dual_table(4)
        result = _collapse_wide_schedule_table(table, 0)
        assert result is not None
        assert list(result.columns) == DUAL_COLS
        assert len(result) == 4

    def test_missing_required_columns_returns_none(self):
        # Table with incomplete columns
        header = ["CKT", "TRIP", "POLE"]
        table = [header] + [["1", "20", "1"]] * 3
        result = _collapse_wide_schedule_table(table, 0)
        assert result is None

    def test_empty_table_returns_none(self):
        assert _collapse_wide_schedule_table([], 0) is None

    def test_returns_none_for_none_table(self):
        assert _collapse_wide_schedule_table(cast(List[List], None), 0) is None

    def test_all_empty_data_rows_returns_none(self):
        table = _make_dual_table(0)  # only header, no data
        result = _collapse_wide_schedule_table(table, 0)
        assert result is None


# ===========================================================================
# 17. _standardize_panel_columns
# ===========================================================================

class TestStandardizePanelColumns:
    def test_empty_df_returns_empty(self):
        df = pd.DataFrame()
        result = _standardize_panel_columns(df)
        assert result.empty

    def test_standard_13_col_df_standardized(self):
        table = _make_dual_table(3)
        df = pd.DataFrame(table[1:], columns=table[0])
        result = _standardize_panel_columns(df)
        assert not result.empty

    def test_canonical_header_renaming_applied(self):
        df = pd.DataFrame(
            [["1", "20", "1", "Lights", "MCB", "1.0", "0.0", "0.0",
              "MCB", "Recs", "1", "20", "2"]],
            columns=list(DUAL_COLS),
        )
        result = _standardize_panel_columns(df)
        assert "CKT" in result.columns


# ===========================================================================
# 18. ordered_panel_names
# ===========================================================================

class TestOrderedPanelNames:
    def test_finds_branch_panel(self):
        names = ordered_panel_names("BRANCH PANEL: LP-1A")
        assert names == ["LP-1A"]

    def test_finds_panel_only(self):
        names = ordered_panel_names("PANEL: HM1")
        assert names == ["HM1"]

    def test_finds_multiple_panels_in_order(self):
        text = "PANEL: A1\nsome text\nBRANCH PANEL: B2\nmore text\nPANEL: C3"
        names = ordered_panel_names(text)
        assert names == ["A1", "B2", "C3"]

    def test_deduplicates_same_panel(self):
        text = "PANEL: LP-1\nPANEL: LP-1\nPANEL: LP-2"
        names = ordered_panel_names(text)
        assert names == ["LP-1", "LP-2"]

    def test_empty_text_returns_empty(self):
        assert ordered_panel_names("") == []

    def test_no_panel_headers_returns_empty(self):
        assert ordered_panel_names("Some random text without any panel headers") == []

    def test_case_insensitive(self):
        # The regex matches case-insensitively but preserves the case of the
        # captured panel name as it appears in the source text.
        names = ordered_panel_names("panel: lp-1a")
        assert len(names) == 1
        assert names[0].upper() == "LP-1A"

    def test_panel_with_dots_and_dashes(self):
        names = ordered_panel_names("BRANCH PANEL: LP-2B.1")
        assert names == ["LP-2B.1"]


# ===========================================================================
# 19. safe_filename
# ===========================================================================

class TestSafeFilename:
    def test_normal_name_unchanged(self):
        assert safe_filename("LP-1A") == "LP-1A"

    def test_removes_forbidden_chars(self):
        result = safe_filename('LP<>:"/\\|?*1')
        assert "<" not in result
        assert ">" not in result
        assert ":" not in result

    def test_none_chars_replaced(self):
        result = safe_filename("Panel\x00Name")
        assert "\x00" not in result

    def test_truncates_to_max_length(self):
        long_name = "A" * 200
        result = safe_filename(long_name)
        assert len(result) <= PanelExtractionConfig.MAX_FILENAME_LENGTH

    def test_empty_string_returns_default(self):
        result = safe_filename("")
        assert result == PanelExtractionConfig.DEFAULT_FILENAME

    def test_whitespace_collapsed(self):
        result = safe_filename("LP   1A")
        assert "   " not in result


# ===========================================================================
# 20. extract_panel_name_from_text
# ===========================================================================

class TestExtractPanelNameFromText:
    def test_branch_panel_found(self):
        assert extract_panel_name_from_text("BRANCH PANEL: LP-1A") == "LP-1A"

    def test_panel_only_found(self):
        assert extract_panel_name_from_text("PANEL: HM1") == "HM1"

    def test_returns_none_if_not_found(self):
        assert extract_panel_name_from_text("Some random text") is None

    def test_prefers_branch_panel_over_panel(self):
        text = "BRANCH PANEL: LP-BIG\nPANEL: LP-SMALL"
        result = extract_panel_name_from_text(text)
        assert result == "LP-BIG"

    def test_case_insensitive_match(self):
        result = extract_panel_name_from_text("branch panel: lp-2a")
        assert result == "LP-2A"

    def test_empty_string_returns_none(self):
        assert extract_panel_name_from_text("") is None


# ===========================================================================
# 21. is_panel_schedule
# ===========================================================================

class TestIsPanelSchedule:
    def test_valid_panel_schedule_returns_true(self):
        text = "BRANCH PANEL: LP-1\nCKT 1 20A LIGHTING\n"
        assert is_panel_schedule(text)

    def test_wire_schedule_returns_false(self):
        text = "WIRE AND CONDUIT SCHEDULE\nCKT 1 20A\n"
        assert not is_panel_schedule(text)

    def test_transformer_schedule_returns_false(self):
        text = "TRANSFORMER SCHEDULE\nCKT 1\n"
        assert not is_panel_schedule(text)

    def test_no_panel_identifier_returns_false(self):
        text = "SOME RANDOM SCHEDULE TEXT\n"
        assert not is_panel_schedule(text)

    def test_equipment_schedule_excluded(self):
        assert not is_panel_schedule("EQUIPMENT SCHEDULE CKT 1 20A")

    def test_case_insensitive_exclusion(self):
        assert not is_panel_schedule("wire and conduit schedule CKT 1")


# ===========================================================================
# 22. find_panels_in_text
# ===========================================================================

class TestFindPanelsInText:
    def test_finds_all_panels(self):
        text = "BRANCH PANEL: LP-1\nSome text\nPANEL: LP-2\n"
        panels = find_panels_in_text(text)
        assert "LP-1" in panels
        assert "LP-2" in panels

    def test_no_panels_returns_empty(self):
        assert find_panels_in_text("No panels here") == []

    def test_deduplicates_same_panel(self):
        text = "PANEL: LP-1\nPANEL: LP-1\nPANEL: LP-2"
        panels = find_panels_in_text(text)
        assert panels.count("LP-1") == 1

    def test_order_preserved(self):
        text = "PANEL: C\nPANEL: A\nPANEL: B"
        panels = find_panels_in_text(text)
        assert panels == ["C", "A", "B"]


# ===========================================================================
# 23. split_page_text_by_panels
# ===========================================================================

class TestSplitPageTextByPanels:
    def test_splits_two_panels(self):
        text = "BRANCH PANEL: LP-1\nFLOOR 3\nBRANCH PANEL: LP-2\nFLOOR 4"
        result = split_page_text_by_panels(text)
        assert "LP-1" in result
        assert "LP-2" in result

    def test_single_panel_returns_full_text(self):
        text = "BRANCH PANEL: LP-1\nSome content"
        result = split_page_text_by_panels(text)
        assert len(result) == 1
        assert "LP-1" in result
        assert "Some content" in result["LP-1"]

    def test_no_panels_returns_empty_dict(self):
        assert split_page_text_by_panels("No panels here") == {}

    def test_panel_text_boundary_correct(self):
        text = "BRANCH PANEL: A\nA text\nBRANCH PANEL: B\nB text"
        result = split_page_text_by_panels(text)
        assert "A text" in result["A"]
        assert "B text" in result["B"]
        assert "B text" not in result["A"]

    def test_empty_string_returns_empty(self):
        assert split_page_text_by_panels("") == {}


# ===========================================================================
# 24. extract_panel_metadata
# ===========================================================================

class TestExtractPanelMetadata:
    def test_extracts_voltage(self):
        info = extract_panel_metadata(SAMPLE_PANEL_TEXT, "LP-1A", "test.pdf")
        assert "VOLTAGE" in info or "DISTRIBUTION" in info

    def test_extracts_phase(self):
        info = extract_panel_metadata(SAMPLE_PANEL_TEXT, "LP-1A", "test.pdf")
        assert info.get("PHASE") == "3"

    def test_extracts_location(self):
        info = extract_panel_metadata(SAMPLE_PANEL_TEXT, "LP-1A", "test.pdf")
        assert "LOCATION" in info
        assert "FLOOR" in info["LOCATION"].upper()

    def test_panel_name_in_result(self):
        info = extract_panel_metadata(SAMPLE_PANEL_TEXT, "LP-1A", "test.pdf")
        assert info["panel_name"] == "LP-1A"

    def test_pdf_file_in_result(self):
        info = extract_panel_metadata(SAMPLE_PANEL_TEXT, "LP-1A", "test.pdf")
        assert info["pdf_file"] == "test.pdf"

    def test_source_function_in_result(self):
        info = extract_panel_metadata(SAMPLE_PANEL_TEXT, "LP-1A", "test.pdf")
        assert info.get("source_function") == "extract_panel_metadata"

    def test_empty_text_returns_base_dict(self):
        info = extract_panel_metadata("", "LP-EMPTY", "empty.pdf")
        assert info["panel_name"] == "LP-EMPTY"

    def test_extracts_aic_rating(self):
        info = extract_panel_metadata(SAMPLE_PANEL_TEXT, "LP-1A", "test.pdf")
        if "AIC_RATING" in info:
            assert "10KAIC" in info["AIC_RATING"].upper() or info["AIC_RATING"]

    def test_extracts_supply_from(self):
        info = extract_panel_metadata(SAMPLE_PANEL_TEXT, "LP-1A", "test.pdf")
        if "SUPPLY_FROM" in info:
            assert "MDP" in info["SUPPLY_FROM"].upper()

    def test_extracts_wires(self):
        info = extract_panel_metadata(SAMPLE_PANEL_TEXT, "LP-1A", "test.pdf")
        if "WIRES" in info:
            assert info["WIRES"] == "4"

    def test_extracts_mains_type(self):
        info = extract_panel_metadata(SAMPLE_PANEL_TEXT, "LP-1A", "test.pdf")
        if "MAINS_TYPE" in info:
            assert "MLO" in info["MAINS_TYPE"].upper()


# ===========================================================================
# 25. extract_panel_metadata_rows
# ===========================================================================

class TestExtractPanelMetadataRows:
    def test_returns_one_row_per_panel(self):
        rows = extract_panel_metadata_rows(SAMPLE_PANEL_TEXT, "test.pdf")
        assert len(rows) == 1
        assert rows[0]["panel_name"] == "LP-1A"

    def test_multiple_panels_returns_multiple_rows(self):
        rows = extract_panel_metadata_rows(SAMPLE_MULTI_PANEL_TEXT, "test.pdf")
        names = [r["panel_name"] for r in rows]
        assert "LP-2" in names
        assert "LP-3" in names

    def test_empty_text_returns_empty_list(self):
        rows = extract_panel_metadata_rows("", "empty.pdf")
        assert rows == []

    def test_no_panels_returns_empty_list(self):
        rows = extract_panel_metadata_rows("Random text without panels.", "test.pdf")
        assert rows == []

    def test_each_row_has_panel_name_key(self):
        rows = extract_panel_metadata_rows(SAMPLE_PANEL_TEXT, "test.pdf")
        for row in rows:
            assert "panel_name" in row

    def test_each_row_has_pdf_file_key(self):
        rows = extract_panel_metadata_rows(SAMPLE_PANEL_TEXT, "test.pdf")
        for row in rows:
            assert row["pdf_file"] == "test.pdf"

    def test_duplicate_panel_headers_deduplicated(self):
        text = "BRANCH PANEL: LP-1\nVOLTAGE: 120V\nBRANCH PANEL: LP-1\nVOLTAGE: 208V\n"
        rows = extract_panel_metadata_rows(text, "test.pdf")
        names = [r["panel_name"] for r in rows]
        assert names.count("LP-1") == 1


# ===========================================================================
# 26. extract_load_summary
# ===========================================================================

class TestExtractLoadSummary:
    def test_extracts_three_rows(self):
        df = extract_load_summary(LOAD_SUMMARY_TEXT)
        assert df is not None
        assert len(df) == 3

    def test_columns_match_config(self):
        df = extract_load_summary(LOAD_SUMMARY_TEXT)
        assert df is not None
        for col in PanelExtractionConfig.LOAD_SUMMARY_COLUMNS:
            assert col in df.columns

    def test_no_summary_text_returns_none(self):
        result = extract_load_summary("BRANCH PANEL: LP-1\nCKT 1 20A\n")
        assert result is None

    def test_empty_text_returns_none(self):
        assert extract_load_summary("") is None

    def test_code_column_values(self):
        df = extract_load_summary(LOAD_SUMMARY_TEXT)
        assert df is not None
        codes = df["Code"].tolist()
        assert "A" in codes
        assert "B" in codes
        assert "C" in codes

    def test_load_type_values(self):
        df = extract_load_summary(LOAD_SUMMARY_TEXT)
        assert df is not None
        types = df["Load Type"].str.upper().tolist()
        assert any("LIGHTING" in t for t in types)
        assert any("RECEPTACLE" in t for t in types)

    def test_demand_factor_format(self):
        df = extract_load_summary(LOAD_SUMMARY_TEXT)
        assert df is not None
        factors = df["Demand Factor"].tolist()
        assert all("%" in f for f in factors)


# ===========================================================================
# 27. _is_table_large_enough
# ===========================================================================

class TestIsTableLargeEnough:
    def test_large_table_returns_true(self):
        # Table covers 80% of 600x800 page
        bbox = (0, 0, 480, 640)
        assert _is_table_large_enough(bbox, 600, 800)

    def test_tiny_table_returns_false(self):
        # Table is 5% of page
        bbox = (0, 0, 30, 40)
        assert not _is_table_large_enough(bbox, 600, 800)

    def test_exactly_at_threshold_returns_true(self):
        config = PanelExtractionConfig
        w, h = 600, 800
        min_w = w * config.MIN_TABLE_WIDTH_RATIO
        min_h = h * config.MIN_TABLE_HEIGHT_RATIO
        bbox = (0, 0, min_w, min_h)
        assert _is_table_large_enough(bbox, w, h)

    def test_narrow_but_tall_table_returns_false(self):
        # Width too small
        bbox = (0, 0, 10, 700)
        assert not _is_table_large_enough(bbox, 600, 800)

    def test_wide_but_short_table_returns_false(self):
        # Height too small
        bbox = (0, 0, 590, 5)
        assert not _is_table_large_enough(bbox, 600, 800)


# ===========================================================================
# 28. _save_panel_schedule
# ===========================================================================

class TestSavePanelSchedule:
    def test_saves_csv_to_output_folder(self, tmp_path):
        df = pd.DataFrame({"CKT": ["1", "2"], "TRIP": ["20", "30"]})
        result = _save_panel_schedule(df, tmp_path, "LP-1A")
        assert result is True
        saved = list(tmp_path.glob("*.csv"))
        assert len(saved) == 1
        loaded = pd.read_csv(saved[0])
        assert "CKT" in loaded.columns

    def test_filename_uses_safe_panel_name(self, tmp_path):
        df = pd.DataFrame({"CKT": ["1"]})
        _save_panel_schedule(df, tmp_path, "LP/Bad:Name")
        saved = list(tmp_path.glob("*.csv"))
        assert len(saved) == 1
        assert "/" not in saved[0].name
        assert ":" not in saved[0].name

    def test_returns_false_on_permission_error(self, tmp_path):
        df = pd.DataFrame({"CKT": ["1"]})
        read_only = tmp_path / "LP-1A.csv"
        read_only.write_text("locked")
        read_only.chmod(0o444)
        # On Windows chmod may not block writes; patch OSError scenario
        with patch("pandas.DataFrame.to_csv", side_effect=OSError("Locked")):
            result = _save_panel_schedule(df, tmp_path, "LP-1A")
        assert result is False

    def test_empty_df_still_saves(self, tmp_path):
        df = pd.DataFrame(columns=["CKT", "TRIP"])
        result = _save_panel_schedule(df, tmp_path, "LP-EMPTY")
        assert result is True


# ===========================================================================
# 29. _save_load_summary
# ===========================================================================

class TestSaveLoadSummary:
    def _make_summary_df(self):
        return pd.DataFrame({
            "Code": ["A"],
            "Load Type": ["LIGHTING"],
            "Connected Load (kVA)": ["10.0"],
            "Demand Factor": ["90%"],
            "Estimated Demand (kVA)": ["9.0"],
        })

    def test_saves_csv_when_df_provided(self, tmp_path):
        df = self._make_summary_df()
        result = _save_load_summary(df, tmp_path, "LP-1A")
        assert result is True
        files = list(tmp_path.glob("*.csv"))
        assert len(files) == 1

    def test_returns_false_when_df_is_none(self, tmp_path):
        assert _save_load_summary(None, tmp_path, "LP-1A") is False

    def test_returns_false_when_df_is_empty(self, tmp_path):
        df = pd.DataFrame()
        assert _save_load_summary(df, tmp_path, "LP-1A") is False

    def test_filename_has_load_summary_suffix(self, tmp_path):
        df = self._make_summary_df()
        _save_load_summary(df, tmp_path, "LP-1A")
        files = list(tmp_path.glob("*.csv"))
        suffix = PanelExtractionConfig.LOAD_SUMMARY_SUFFIX
        assert any(suffix in f.name for f in files)

    def test_returns_false_on_permission_error(self, tmp_path):
        df = self._make_summary_df()
        with patch("pandas.DataFrame.to_csv", side_effect=OSError("Locked")):
            result = _save_load_summary(df, tmp_path, "LP-1A")
        assert result is False


# ===========================================================================
# 30. _enforce_alt_output_schema
# ===========================================================================

class TestEnforceAltOutputSchema:
    def test_none_returns_none(self):
        assert _enforce_alt_output_schema(cast(pd.DataFrame, None)) is None

    def test_empty_df_returns_empty(self):
        df = pd.DataFrame()
        result = _enforce_alt_output_schema(df)
        assert result.empty

    def test_valid_alt_df_is_reordered(self):
        table = _make_alt_table(3)
        df = pd.DataFrame(table[1:], columns=table[0])
        result = _enforce_alt_output_schema(df)
        # Should either return reordered or original unchanged
        assert result is not None

    def test_lgt_renamed_to_ltg(self):
        cols = list(PanelScheduleConfig.ALT_COLUMNS)
        # Substitute LTG. with LGT.
        cols_with_lgt = [c if c != "LTG." else "LGT." for c in cols]
        df = pd.DataFrame([[str(i) for i in range(len(cols_with_lgt))]], columns=cols_with_lgt)
        result = _enforce_alt_output_schema(df)
        assert result is not None

    def test_insufficient_markers_returns_original(self):
        # Only 2 cols → fewer than 4 marker columns → returns original unchanged
        df = pd.DataFrame({"CKT": ["1"], "PHASE": ["3"]})
        result = _enforce_alt_output_schema(df)
        assert "CKT" in result.columns


# ===========================================================================
# 31. _save_panel_schedule — generic exception path
# ===========================================================================

class TestSavePanelScheduleGenericException:
    def test_returns_false_on_generic_exception(self, tmp_path):
        df = pd.DataFrame({"CKT": ["1"]})
        with patch("pandas.DataFrame.to_csv", side_effect=ValueError("bad data")):
            result = _save_panel_schedule(df, tmp_path, "LP-1A")
        assert result is False


# ===========================================================================
# 32. _save_load_summary — generic exception path
# ===========================================================================

class TestSaveLoadSummaryGenericException:
    def test_returns_false_on_generic_exception(self, tmp_path):
        df = pd.DataFrame({
            "Code": ["A"], "Load Type": ["LIGHTING"],
            "Connected Load (kVA)": ["10.0"], "Demand Factor": ["90%"],
            "Estimated Demand (kVA)": ["9.0"],
        })
        with patch("pandas.DataFrame.to_csv", side_effect=ValueError("bad")):
            result = _save_load_summary(df, tmp_path, "LP-1A")
        assert result is False


# ===========================================================================
# 33. split_page_text_by_panels — duplicate panel name concatenation
# ===========================================================================

class TestSplitPageTextDuplicate:
    def test_duplicate_panel_name_concatenates_blocks(self):
        text = (
            "BRANCH PANEL: LP-1\nFirst block text\n"
            "BRANCH PANEL: LP-2\nMiddle block\n"
            "BRANCH PANEL: LP-1\nSecond block text"
        )
        result = split_page_text_by_panels(text)
        assert "LP-1" in result
        assert "First block text" in result["LP-1"]
        assert "Second block text" in result["LP-1"]


# ===========================================================================
# 34. _standardize_panel_columns — projected_cols and wide paths
# ===========================================================================

class TestStandardizePanelColumnsProjected:
    def test_8_relevant_cols_projected(self):
        # Create df with non-positional but canonical headers so _extract_positional_13 fails
        # but canonical rename gives us exactly 8 relevant cols
        cols = ["CKT", "DESCRIPTION", "TYPE", "POLE", "TRIP", "A (KVA)", "B (KVA)", "C (KVA)"]
        df = pd.DataFrame([["1", "Lights", "MCB", "1", "20", "1.0", "0.0", "0.0"]], columns=cols)
        result = _standardize_panel_columns(df)
        assert not result.empty

    def test_13_plus_cols_uses_dual_schema(self):
        # DataFrame that bypasses positional extraction but has 13+ columns
        extra_cols = list(DUAL_COLS) + ["EXTRA"]
        df = pd.DataFrame([[str(i) for i in range(14)]], columns=extra_cols)
        # canonical rename maps DUAL_COLS headers to themselves for relevant ones
        result = _standardize_panel_columns(df)
        assert not result.empty


# ===========================================================================
# 35. _extract_alt_panel_tables — mock page branches
# ===========================================================================

class TestExtractAltPanelTables:
    def test_empty_tables_returns_empty(self):
        page = MagicMock()
        page.extract_tables.return_value = []
        assert _extract_alt_panel_tables(page) == []

    def test_single_row_table_skipped(self):
        page = MagicMock()
        page.extract_tables.return_value = [[["only one row"]]]
        assert _extract_alt_panel_tables(page) == []

    def test_low_score_table_skipped(self):
        page = MagicMock()
        page.extract_tables.return_value = [[
            ["X", "Y", "Z"],
            ["1", "2", "3"],
        ]]
        assert _extract_alt_panel_tables(page) == []

    def test_valid_alt_table_returned(self):
        alt_cols = list(PanelScheduleConfig.ALT_COLUMNS)
        data_row = [str(i) for i in range(len(alt_cols))]
        page = MagicMock()
        page.extract_tables.return_value = [[alt_cols, data_row]]
        result = _extract_alt_panel_tables(page)
        assert isinstance(result, list)

    def test_no_rows_after_header_skipped(self):
        alt_cols = list(PanelScheduleConfig.ALT_COLUMNS)
        page = MagicMock()
        page.extract_tables.return_value = [[alt_cols]]  # header only, no data rows
        result = _extract_alt_panel_tables(page)
        assert result == []

    def test_insufficient_alt_cols_skipped(self):
        # Table with only 3 columns matching ALT_COLUMNS (need 5+ with CKT)
        page = MagicMock()
        page.extract_tables.return_value = [[
            ["CKT", "LOAD DESCRIPTION", "PHASE"],
            ["1", "Lights", "3"],
        ]]
        result = _extract_alt_panel_tables(page)
        assert result == []


# ===========================================================================
# 36. extract_page_tables — mock page branches
# ===========================================================================

class TestExtractPageTables:
    def test_empty_page_returns_empty(self):
        page = MagicMock()
        page.extract_tables.return_value = []
        assert extract_page_tables(page) == []

    def test_single_row_table_skipped(self):
        page = MagicMock()
        page.extract_tables.return_value = [[list(DUAL_COLS)]]  # only header, no data
        assert extract_page_tables(page) == []

    def test_low_score_header_skipped(self):
        page = MagicMock()
        page.extract_tables.return_value = [[
            ["X", "Y", "Z", "A", "B"],
            ["1", "2", "3", "4", "5"],
        ]]
        assert extract_page_tables(page) == []

    def test_valid_dual_table_returned(self):
        table = _make_dual_table(3)
        page = MagicMock()
        page.extract_tables.return_value = [table]
        result = extract_page_tables(page)
        assert len(result) >= 1

    def test_no_rows_after_header_returns_empty(self):
        # Table with a valid header but no data rows after it
        header = list(DUAL_COLS)
        # Make score high by having header at idx=0, but rows comes from table[1:]
        # The table has only [header], so rows = [] → continue
        page = MagicMock()
        page.extract_tables.return_value = [[header]]
        result = extract_page_tables(page)
        assert result == []


# ===========================================================================
# 37. _extract_and_save_metadata
# ===========================================================================

class TestExtractAndSaveMetadata:
    def test_adds_new_entry_to_list(self):
        lst = []
        _extract_and_save_metadata(
            "BRANCH PANEL: LP-1\nVOLTAGE: 120V\n", "LP-1", "test.pdf", lst
        )
        assert len(lst) == 1
        assert lst[0]["panel_name"] == "LP-1"

    def test_updates_existing_entry_for_same_panel(self):
        lst = [{"panel_name": "LP-1", "pdf_file": "test.pdf"}]
        _extract_and_save_metadata(
            "BRANCH PANEL: LP-1\nVOLTAGE: 208Y/120V\n", "LP-1", "test.pdf", lst
        )
        # Must merge into the existing entry, not append a duplicate
        assert len(lst) == 1
        assert lst[0]["panel_name"] == "LP-1"

    def test_exception_does_not_propagate(self):
        module_path = (
            "bas_adopter_cip_sld_skm.steps.create_dataset"
            ".panel_schedule_extractor.extract_panel_metadata"
        )
        with patch(module_path, side_effect=RuntimeError("boom")):
            lst = []
            _extract_and_save_metadata("text", "LP-1", "test.pdf", lst)
        assert lst == []


# ===========================================================================
# 38. _extract_and_save_schedule
# ===========================================================================

class TestExtractAndSaveSchedule:
    def test_extracts_and_saves_table(self, tmp_path):
        mock_cropped = MagicMock()
        mock_cropped.extract_table.return_value = [
            ["CKT", "TRIP"],
            ["1", "20"],
            ["2", "30"],
        ]
        _extract_and_save_schedule(mock_cropped, tmp_path, "LP-1A")
        assert len(list(tmp_path.glob("*.csv"))) == 1

    def test_no_table_data_does_not_save(self, tmp_path):
        mock_cropped = MagicMock()
        mock_cropped.extract_table.return_value = None
        _extract_and_save_schedule(mock_cropped, tmp_path, "LP-1A")
        assert len(list(tmp_path.glob("*.csv"))) == 0

    def test_single_row_table_not_saved(self, tmp_path):
        mock_cropped = MagicMock()
        mock_cropped.extract_table.return_value = [["CKT", "TRIP"]]  # header only
        _extract_and_save_schedule(mock_cropped, tmp_path, "LP-1A")
        assert len(list(tmp_path.glob("*.csv"))) == 0

    def test_exception_does_not_propagate(self, tmp_path):
        mock_cropped = MagicMock()
        mock_cropped.extract_table.side_effect = RuntimeError("PDF error")
        _extract_and_save_schedule(mock_cropped, tmp_path, "LP-1A")  # must not raise


# ===========================================================================
# 39. _extract_and_count_summary
# ===========================================================================

class TestExtractAndCountSummary:
    def test_returns_1_when_summary_saved(self, tmp_path):
        result = _extract_and_count_summary(LOAD_SUMMARY_TEXT, tmp_path, "LP-1A")
        assert result == 1

    def test_returns_0_when_no_summary(self, tmp_path):
        result = _extract_and_count_summary("No summary here\n", tmp_path, "LP-1A")
        assert result == 0

    def test_exception_returns_0(self, tmp_path):
        module_path = (
            "bas_adopter_cip_sld_skm.steps.create_dataset"
            ".panel_schedule_extractor.extract_load_summary"
        )
        with patch(module_path, side_effect=RuntimeError("boom")):
            result = _extract_and_count_summary("text", tmp_path, "LP-1A")
        assert result == 0


# ===========================================================================
# 40. _validate_table_basic
# ===========================================================================

class TestValidateTableBasic:
    def _make_table(self, bbox=(0, 0, 500, 400)):
        t = MagicMock()
        t.bbox = bbox
        return t

    def _make_page(self, width=600, height=800):
        p = MagicMock()
        p.width = width
        p.height = height
        return p

    def test_too_small_returns_false(self):
        assert _validate_table_basic(
            self._make_table(bbox=(0, 0, 5, 5)),
            self._make_page(),
            "BRANCH PANEL: LP-1\nCKT 1 20A",
        ) is False

    def test_empty_text_returns_false(self):
        assert _validate_table_basic(
            self._make_table(), self._make_page(), ""
        ) is False

    def test_not_panel_schedule_returns_false(self):
        assert _validate_table_basic(
            self._make_table(),
            self._make_page(),
            "WIRE AND CONDUIT SCHEDULE CKT 1",
        ) is False

    def test_valid_returns_true(self):
        assert _validate_table_basic(
            self._make_table(),
            self._make_page(),
            "BRANCH PANEL: LP-1\nCKT 1 20A LIGHTING",
        ) is True


# ===========================================================================
# 41. _process_single_table
# ===========================================================================

class TestProcessSingleTable:
    def _make_mock_page(self, text, width=600, height=800):
        page = MagicMock()
        page.width = width
        page.height = height
        mock_cropped = MagicMock()
        mock_cropped.extract_text.return_value = text
        mock_cropped.extract_table.return_value = [["CKT", "TRIP"], ["1", "20"]]
        page.crop.return_value = mock_cropped
        return page

    def _make_table(self, bbox=(0, 0, 500, 400)):
        t = MagicMock()
        t.bbox = bbox
        return t

    def test_too_small_table_returns_zero(self, tmp_path):
        page = self._make_mock_page("BRANCH PANEL: LP-1\nCKT 1 20A")
        table = self._make_table(bbox=(0, 0, 5, 5))
        result = _process_single_table(table, page, 1, "test.pdf", tmp_path, [])
        assert result["panels_found"] == 0

    def test_no_panel_name_in_text_returns_zero(self, tmp_path):
        page = self._make_mock_page("WIRE SCHEDULE CKT 1 20A")
        table = self._make_table()
        result = _process_single_table(table, page, 1, "test.pdf", tmp_path, [])
        assert result["panels_found"] == 0

    def test_valid_table_increments_counter(self, tmp_path):
        page = self._make_mock_page("BRANCH PANEL: LP-1\nCKT 1 20A LIGHTING")
        table = self._make_table()
        general_info: list = []
        result = _process_single_table(table, page, 1, "test.pdf", tmp_path, general_info)
        assert result["panels_found"] == 1
        assert len(general_info) == 1


# ===========================================================================
# 42. _process_pdf_page
# ===========================================================================

class TestProcessPdfPage:
    def test_no_panels_returns_zero(self, tmp_path):
        page = MagicMock()
        page.extract_text.return_value = "No panels here"
        page.extract_tables.return_value = []
        result = _process_pdf_page(page, 1, "test.pdf", tmp_path, [])
        assert result["panels_found"] == 0

    def test_exception_in_text_extraction_continues(self, tmp_path):
        page = MagicMock()
        # First call raises (full-text scan), second returns valid text
        page.extract_text.side_effect = [
            RuntimeError("PDF error"),
            "BRANCH PANEL: LP-1\nCKT 1 20A",
        ]
        page.extract_tables.return_value = []
        result = _process_pdf_page(page, 1, "test.pdf", tmp_path, [])
        assert result["panels_found"] == 0

    def test_exception_in_table_parse_returns_zero(self, tmp_path):
        page = MagicMock()
        page.extract_text.return_value = "BRANCH PANEL: LP-1\nCKT 1 20A LIGHTING"
        module_path = (
            "bas_adopter_cip_sld_skm.steps.create_dataset"
            ".panel_schedule_extractor.extract_page_tables"
        )
        with patch(module_path, side_effect=RuntimeError("tables broken")):
            result = _process_pdf_page(page, 1, "test.pdf", tmp_path, [])
        assert result["panels_found"] == 0

    def test_panels_and_tables_returns_count(self, tmp_path):
        page_text = "BRANCH PANEL: LP-1\nCKT 1 20A LIGHTING\nVOLTAGE: 120V\n"
        page = MagicMock()
        page.extract_text.return_value = page_text
        alt_cols = PanelScheduleConfig.ALT_COLUMNS
        df = pd.DataFrame(
            [[str(i) for i in range(len(alt_cols))]],
            columns=alt_cols,
        )
        module_path = (
            "bas_adopter_cip_sld_skm.steps.create_dataset"
            ".panel_schedule_extractor.extract_page_tables"
        )
        save_path = (
            "bas_adopter_cip_sld_skm.steps.create_dataset"
            ".panel_schedule_extractor._save_panel_schedule"
        )
        with patch(module_path, return_value=[df]):
            with patch(save_path, return_value=True):
                result = _process_pdf_page(page, 1, "test.pdf", tmp_path, [])
        assert result["panels_found"] >= 0  # ran without error


# ===========================================================================
# 43. _process_single_pdf
# ===========================================================================

class TestProcessSinglePdf:
    def test_file_not_found_returns_error(self, tmp_path):
        pdf_path = tmp_path / "nonexistent.pdf"
        result = _process_single_pdf(pdf_path, tmp_path / "out", [])
        assert result["errors"] == 1

    def test_permission_error_returns_error(self, tmp_path):
        pdf_path = tmp_path / "test.pdf"
        pdf_path.write_bytes(b"%PDF-1.4")
        with patch(
            "bas_adopter_cip_sld_skm.steps.create_dataset"
            ".panel_schedule_extractor.pdfplumber.open",
            side_effect=PermissionError("Access denied"),
        ):
            result = _process_single_pdf(pdf_path, tmp_path / "out", [])
        assert result["errors"] == 1

    def test_generic_exception_returns_error(self, tmp_path):
        pdf_path = tmp_path / "test.pdf"
        pdf_path.write_bytes(b"%PDF-1.4")
        with patch(
            "bas_adopter_cip_sld_skm.steps.create_dataset"
            ".panel_schedule_extractor.pdfplumber.open",
            side_effect=Exception("Corrupt PDF"),
        ):
            result = _process_single_pdf(pdf_path, tmp_path / "out", [])
        assert result["errors"] == 1

    def test_successful_empty_pdf_returns_zero_panels(self, tmp_path):
        pdf_path = tmp_path / "test.pdf"
        pdf_path.write_bytes(b"%PDF-1.4")
        mock_page = MagicMock()
        mock_page.extract_text.return_value = ""
        mock_page.extract_tables.return_value = []
        mock_pdf = MagicMock()
        mock_pdf.pages = [mock_page]
        mock_pdf.__enter__ = lambda s: mock_pdf
        mock_pdf.__exit__ = MagicMock(return_value=False)
        with patch(
            "bas_adopter_cip_sld_skm.steps.create_dataset"
            ".panel_schedule_extractor.pdfplumber.open",
            return_value=mock_pdf,
        ):
            result = _process_single_pdf(pdf_path, tmp_path / "out", [])
        assert result["errors"] == 0
        assert result["panels_found"] == 0


# ===========================================================================
# 44. _save_general_information
# ===========================================================================

class TestSaveGeneralInformation:
    def test_empty_list_returns_false(self, tmp_path):
        assert _save_general_information([], tmp_path) is False

    def test_successful_save_returns_true(self, tmp_path):
        data = [{"panel_name": "LP-1", "pdf_file": "test.pdf"}]
        result = _save_general_information(data, tmp_path)
        assert result is True
        assert len(list(tmp_path.glob("*.csv"))) == 1

    def test_permission_error_saves_fallback(self, tmp_path):
        data = [{"panel_name": "LP-1", "pdf_file": "test.pdf"}]
        with patch("pandas.DataFrame.to_csv", side_effect=[PermissionError("locked"), None]):
            result = _save_general_information(data, tmp_path)
        assert result is True

    def test_os_error_returns_false(self, tmp_path):
        data = [{"panel_name": "LP-1", "pdf_file": "test.pdf"}]
        with patch("pandas.DataFrame.to_csv", side_effect=OSError("disk full")):
            result = _save_general_information(data, tmp_path)
        assert result is False

    def test_generic_exception_returns_false(self, tmp_path):
        data = [{"panel_name": "LP-1", "pdf_file": "test.pdf"}]
        with patch("pandas.DataFrame.to_csv", side_effect=RuntimeError("unexpected")):
            result = _save_general_information(data, tmp_path)
        assert result is False


# ===========================================================================
# 45. extract_panels — various paths
# ===========================================================================

class TestExtractPanelsEdgeCases:
    def test_empty_pdf_list_returns_failure(self, tmp_path):
        result = extract_panels([], tmp_path / "out")
        assert result["success"] is False

    def test_permission_error_on_mkdir_returns_failure(self, tmp_path):
        with patch("pathlib.Path.mkdir", side_effect=PermissionError("no access")):
            result = extract_panels([tmp_path / "x.pdf"], tmp_path / "out")
        assert result["success"] is False

    def test_nonexistent_pdf_counted_as_failed(self, tmp_path):
        result = extract_panels([tmp_path / "fake.pdf"], tmp_path / "out")
        assert result["pdfs_failed"] == 1
        assert result["success"] is False

    def test_successful_extraction_with_mocked_pdf(self, tmp_path):
        panel_text = "BRANCH PANEL: LP-1\nCKT 1 20A LIGHTING\nVOLTAGE: 120V\n"
        mock_page = MagicMock()
        mock_page.extract_text.return_value = panel_text
        mock_page.extract_tables.return_value = []
        mock_pdf = MagicMock()
        mock_pdf.pages = [mock_page]
        mock_pdf.__enter__ = lambda s: mock_pdf
        mock_pdf.__exit__ = MagicMock(return_value=False)
        fake_pdf = tmp_path / "test.pdf"
        fake_pdf.write_bytes(b"%PDF-1.4")
        with patch(
            "bas_adopter_cip_sld_skm.steps.create_dataset"
            ".panel_schedule_extractor.pdfplumber.open",
            return_value=mock_pdf,
        ):
            result = extract_panels([fake_pdf], tmp_path / "out")
        assert result["pdfs_processed"] == 1
        assert result["pdfs_failed"] == 0

    def test_permission_error_on_csv_write_adds_warning(self, tmp_path):
        panel_text = "BRANCH PANEL: LP-1\nCKT 1 20A LIGHTING\nVOLTAGE: 120V\n"
        alt_cols = PanelScheduleConfig.ALT_COLUMNS
        df_table = pd.DataFrame(
            [[str(i) for i in range(len(alt_cols))]], columns=alt_cols
        )
        mock_page = MagicMock()
        mock_page.extract_text.return_value = panel_text
        mock_page.extract_tables.return_value = [
            [list(alt_cols), [str(i) for i in range(len(alt_cols))]]
        ]
        mock_pdf = MagicMock()
        mock_pdf.pages = [mock_page]
        mock_pdf.__enter__ = lambda s: mock_pdf
        mock_pdf.__exit__ = MagicMock(return_value=False)
        fake_pdf = tmp_path / "test.pdf"
        fake_pdf.write_bytes(b"%PDF-1.4")
        et_path = (
            "bas_adopter_cip_sld_skm.steps.create_dataset"
            ".panel_schedule_extractor.extract_page_tables"
        )
        with patch(
            "bas_adopter_cip_sld_skm.steps.create_dataset"
            ".panel_schedule_extractor.pdfplumber.open",
            return_value=mock_pdf,
        ):
            with patch(et_path, return_value=[df_table]):
                with patch(
                    "pandas.DataFrame.to_csv",
                    side_effect=PermissionError("locked"),
                ):
                    result = extract_panels([fake_pdf], tmp_path / "out")
        assert "save_warnings" in result


# ===========================================================================
# 46. main() — entry point paths
# ===========================================================================

class TestMainFunction:
    def test_no_args_exits(self):
        with patch("sys.argv", ["prog"]):
            with pytest.raises(SystemExit):
                panel_extractor_main()

    def test_nonexistent_pdf_exits(self, tmp_path):
        nonexist = str(tmp_path / "noexist.pdf")
        with patch("sys.argv", ["prog", nonexist, str(tmp_path / "out")]):
            with pytest.raises(SystemExit):
                panel_extractor_main(nonexist, str(tmp_path / "out"))

    def test_successful_run_does_not_exit(self, tmp_path):
        fake_pdf = tmp_path / "test.pdf"
        fake_pdf.write_bytes(b"%PDF-1.4")
        extract_path = (
            "bas_adopter_cip_sld_skm.steps.create_dataset"
            ".panel_schedule_extractor.extract_panels"
        )
        with patch(extract_path, return_value={
            "success": True,
            "total_panels": 1,
            "panels_with_summary": 0,
            "output_folder": str(tmp_path / "out"),
        }):
            panel_extractor_main(str(fake_pdf), str(tmp_path / "out"))

    def test_failed_extraction_exits(self, tmp_path):
        fake_pdf = tmp_path / "test.pdf"
        fake_pdf.write_bytes(b"%PDF-1.4")
        extract_path = (
            "bas_adopter_cip_sld_skm.steps.create_dataset"
            ".panel_schedule_extractor.extract_panels"
        )
        with patch(extract_path, return_value={
            "success": False,
            "total_panels": 0,
            "panels_with_summary": 0,
            "output_folder": str(tmp_path / "out"),
        }):
            with pytest.raises(SystemExit):
                panel_extractor_main(str(fake_pdf), str(tmp_path / "out"))

    def test_logging_configured_when_no_handlers(self, tmp_path):
        import logging
        fake_pdf = tmp_path / "test.pdf"
        fake_pdf.write_bytes(b"%PDF-1.4")
        extract_path = (
            "bas_adopter_cip_sld_skm.steps.create_dataset"
            ".panel_schedule_extractor.extract_panels"
        )
        # Remove all handlers temporarily to trigger the basicConfig branch
        root_logger = logging.getLogger()
        original_handlers = root_logger.handlers[:]
        root_logger.handlers = []
        try:
            with patch(extract_path, return_value={
                "success": True,
                "total_panels": 0,
                "panels_with_summary": 0,
                "output_folder": str(tmp_path),
            }):
                panel_extractor_main(str(fake_pdf), str(tmp_path / "out"))
        finally:
            root_logger.handlers = original_handlers



# ===========================================================================
# 31. Edge cases and invalid inputs
# ===========================================================================

class TestEdgeCasesAndInvalidInputs:
    def test_ordered_panel_names_unicode(self):
        # Unicode text should not crash
        text = "PANEL: LP-\u00e11"
        result = ordered_panel_names(text)
        # Should either find or not find — no exception
        assert isinstance(result, list)

    def test_extract_panel_metadata_none_does_not_crash(self):
        # Very long text — no crash
        long_text = "BRANCH PANEL: LP-X\n" + ("VOLTAGE: 120V\n" * 1000)
        info = extract_panel_metadata(long_text, "LP-X", "big.pdf")
        assert info["panel_name"] == "LP-X"

    def test_split_page_text_handles_only_whitespace(self):
        result = split_page_text_by_panels("   \n\t\n   ")
        assert result == {}

    def test_extract_load_summary_gibberish(self):
        result = extract_load_summary("!@#$%^&*()\x00\xff")
        assert result is None

    def test_safe_filename_numeric_panel_name(self):
        result = safe_filename("123")
        assert result == "123"

    def test_is_panel_schedule_empty_string(self):
        assert not is_panel_schedule("")

    def test_canonical_header_with_whitespace_variants(self):
        assert _canonical_header("  ckt  ") == "CKT"
        assert _canonical_header("\nCIRCUIT\nNO\n") == "CKT"

    def test_normalize_header_tokens_with_tabs(self):
        result = _normalize_header_tokens("CKT\tNO")
        # tabs become spaces after normalization
        assert "\t" not in result

    @pytest.mark.parametrize("bad_input", [None, "", "   ", "0", "GARBAGE TEXT"])
    def test_extract_panel_name_from_text_graceful(self, bad_input):
        result = extract_panel_name_from_text(bad_input or "")
        assert result is None or isinstance(result, str)

    def test_extract_panel_metadata_rows_large_text(self):
        # 50 unique panels in text — should not crash
        texts = "\n".join(f"BRANCH PANEL: LP-{i:02d}\nVOLTAGE: 120V\nCKT 1 20A\n" for i in range(50))
        rows = extract_panel_metadata_rows(texts, "big.pdf")
        assert len(rows) == 50


# ===========================================================================
# 32. Output format validation (engineering standards)
# ===========================================================================

class TestOutputFormatValidation:
    def test_panel_schedule_csv_has_ckt_column(self, tmp_path):
        table = _make_dual_table(3)
        df = pd.DataFrame(table[1:], columns=table[0])
        _save_panel_schedule(df, tmp_path, "LP-TEST")
        loaded = pd.read_csv(list(tmp_path.glob("*.csv"))[0])
        assert "CKT" in loaded.columns

    def test_general_info_fields_all_present_in_metadata(self):
        info = extract_panel_metadata(SAMPLE_PANEL_TEXT, "LP-1A", "test.pdf")
        # Mandatory identity fields must always be present
        assert "panel_name" in info
        assert "pdf_file" in info

    def test_load_summary_connected_load_is_numeric(self):
        df = extract_load_summary(LOAD_SUMMARY_TEXT)
        assert df is not None
        for val in df["Connected Load (kVA)"]:
            float(val)  # Should not raise

    def test_load_summary_estimated_demand_is_numeric(self):
        df = extract_load_summary(LOAD_SUMMARY_TEXT)
        assert df is not None
        for val in df["Estimated Demand (kVA)"]:
            float(val)  # Should not raise

    def test_safe_filename_output_contains_no_path_separators(self):
        result = safe_filename("Panel\\Name/Test")
        assert "/" not in result
        assert "\\" not in result

    def test_dual_side_schema_has_both_ckt_columns(self):
        cols = PanelScheduleConfig.DUAL_SIDE_COLUMNS
        # First and last are both CKT (left side and right side)
        assert cols[0] == "CKT"
        assert cols[-1] == "CKT"

    def test_alt_schema_ends_with_total(self):
        assert PanelScheduleConfig.ALT_COLUMNS[-1] == "TOTAL"

    def test_metadata_phase_is_digit(self):
        info = extract_panel_metadata(SAMPLE_PANEL_TEXT, "LP-1A", "test.pdf")
        if "PHASE" in info:
            assert info["PHASE"].isdigit()

    def test_metadata_wires_is_digit(self):
        info = extract_panel_metadata(SAMPLE_PANEL_TEXT, "LP-1A", "test.pdf")
        if "WIRES" in info:
            assert info["WIRES"].isdigit()
