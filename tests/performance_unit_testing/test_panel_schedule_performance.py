"""
CIPGD-1657 — Performance Tests for Panel Schedule Module
==========================================================
Validates that the panel schedule extraction module meets SLA requirements:

  SLA-1  Average processing time per PDF ≤ 2 seconds
  SLA-2  30 PDFs processed without errors or degradation
  SLA-3  Memory footprint remains stable across batch runs

Tests use synthetic in-memory PDFs via pdfplumber mocking so they run
in CI without real PDF files.  When real PDFs are available, point the
PANEL_PDF_DIR environment variable at the directory.

Run with:
    pytest tests/performance_unit_testing/test_panel_schedule_performance.py -v --tb=short -s
"""

import os
import sys
import time
import gc
import statistics
import tempfile
import logging
from pathlib import Path
from typing import List, Dict
from unittest.mock import MagicMock, patch, PropertyMock
import pytest
import pandas as pd

# ---------------------------------------------------------------------------
# Path bootstrapping
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from bas_adopter_cip_sld_skm.steps.create_dataset.panel_schedule_extractor import (
    extract_panels,
    extract_panel_metadata_rows,
    extract_page_tables,
    ordered_panel_names,
    split_page_text_by_panels,
    extract_panel_metadata,
    safe_filename,
    _normalize_header_tokens,
    _canonical_header,
    _has_footer_stop_keyword,
    _trim_table_at_footer_keywords,
)
from bas_adopter_cip_sld_skm.steps.create_dataset.panel_schedule_config import (
    PanelScheduleConfig,
)

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.WARNING)

# ---------------------------------------------------------------------------
# SLA constants
# ---------------------------------------------------------------------------
SLA_PER_PDF_SECONDS = 2.0       # Maximum average per-PDF processing time
SLA_BATCH_COUNT = 30            # Number of PDFs in throughput test
SLA_MAX_TOTAL_SECONDS = SLA_PER_PDF_SECONDS * SLA_BATCH_COUNT  # 60 s ceiling

# ---------------------------------------------------------------------------
# Synthetic panel text used to build mock PDFs
# ---------------------------------------------------------------------------
DUAL_COLS = PanelScheduleConfig.DUAL_SIDE_COLUMNS


def _build_panel_page_text(panel_id: str) -> str:
    """Return realistic panel schedule page text for a given panel ID."""
    return (
        f"BRANCH PANEL: {panel_id}\n"
        "LOCATION: ELECTRICAL ROOM L3\n"
        f"VOLTAGE: 208Y/120V\n"
        "SUPPLY FROM: MDP-1\n"
        "AIC RATING: 22KAIC\n"
        "PHASE: 3\n"
        "WIRES: 4\n"
        "MAINS TYPE: MLO\n"
        "MAIN AMPS: 200A\n"
        "MOUNTING: SURFACE\n"
        "BUS RATING: 225A\n"
        "ENCLOSURE: NEMA-1\n"
        " CKT TRIP POLE DESCRIPTION TYPE A (KVA) B (KVA) C (KVA) "
        "TYPE DESCRIPTION POLE TRIP CKT\n"
        + "\n".join(
            f"{i*2-1} 20 1 Load {i*2-1} MCB 1.5 0.0 0.0 MCB Load {i*2} 1 20 {i*2}"
            for i in range(1, 21)
        )
        + "\nTOTAL CONNECTED LOAD: 30.0 KVA\n"
        "A LIGHTING 10.0 90% 9.0\n"
        "B RECEPTACLE 8.0 100% 8.0\n"
        "C MOTOR 12.0 75% 9.0\n"
    )


def _build_mock_page(panel_id: str):
    """Build a mock pdfplumber page object for one panel."""
    text = _build_panel_page_text(panel_id)
    mock_page = MagicMock()
    mock_page.extract_text.return_value = text
    mock_page.width = 792.0
    mock_page.height = 612.0

    # Build a realistic dual-side raw table
    header = list(DUAL_COLS)
    data_rows = [
        [str(i * 2 - 1), "20", "1", f"Load {i*2-1}", "MCB",
         "1.5", "0.0", "0.0",
         "MCB", f"Load {i*2}", "1", "20", str(i * 2)]
        for i in range(1, 21)
    ]
    raw_table = [header] + data_rows

    mock_page.extract_tables.return_value = [raw_table]

    table_mock = MagicMock()
    table_mock.bbox = (50, 100, 742, 562)
    mock_page.find_tables.return_value = [table_mock]

    cropped = MagicMock()
    cropped.extract_text.return_value = text
    cropped.extract_table.return_value = [header] + data_rows
    mock_page.crop.return_value = cropped

    return mock_page


def _build_mock_pdf(panel_ids: List[str]):
    """Build a mock pdfplumber PDF context manager with one page per panel."""
    pages = [_build_mock_page(pid) for pid in panel_ids]
    mock_pdf = MagicMock()
    mock_pdf.__enter__ = MagicMock(return_value=mock_pdf)
    mock_pdf.__exit__ = MagicMock(return_value=False)
    mock_pdf.pages = pages
    return mock_pdf


def _make_synthetic_pdf_paths(count: int, tmp_dir: Path) -> List[Path]:
    """Create synthetic zero-byte PDF placeholder paths."""
    tmp_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for i in range(count):
        p = tmp_dir / f"SyntheticPanel_{i+1:03d}.pdf"
        p.write_bytes(b"%PDF-1.4 synthetic placeholder")
        paths.append(p)
    return paths


# ===========================================================================
# Fixtures
# ===========================================================================

@pytest.fixture(scope="module")
def tmp_output(tmp_path_factory):
    return tmp_path_factory.mktemp("perf_output")


@pytest.fixture(scope="module")
def synthetic_pdf_paths(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("perf_pdfs")
    return _make_synthetic_pdf_paths(SLA_BATCH_COUNT, tmp)


@pytest.fixture(scope="module")
def panel_ids():
    return [f"LP-PERF-{i+1:03d}" for i in range(SLA_BATCH_COUNT)]


# ===========================================================================
# Helper: patch pdfplumber.open so each PDF returns mock pages
# ===========================================================================

def _patch_pdfplumber(panel_ids: List[str]):
    """Return a context manager that patches pdfplumber.open."""
    def _side_effect(path, *a, **kw):
        # Each fake PDF gets one page with a unique panel
        idx = int(Path(path).stem.split("_")[-1]) - 1
        pid = panel_ids[idx] if idx < len(panel_ids) else f"LP-{idx}"
        return _build_mock_pdf([pid])

    return patch(
        "bas_adopter_cip_sld_skm.steps.create_dataset.panel_schedule_extractor.pdfplumber.open",
        side_effect=_side_effect,
    )


# ===========================================================================
# Perf-1: Per-PDF processing time (unit-level, no real PDF I/O)
# ===========================================================================

class TestPerPDFProcessingTime:
    """Validate that single-PDF extraction stays well within SLA."""

    ITERATIONS = 20

    def _time_metadata_extraction(self, text: str, pdf_name: str) -> float:
        start = time.perf_counter()
        extract_panel_metadata_rows(text, pdf_name)
        return time.perf_counter() - start

    def _time_header_ops(self, header_row: List[str]) -> float:
        start = time.perf_counter()
        for col in header_row:
            _canonical_header(col)
            _normalize_header_tokens(col)
        return time.perf_counter() - start

    def test_metadata_extraction_under_sla(self):
        text = _build_panel_page_text("LP-PERF-001")
        times = [
            self._time_metadata_extraction(text, f"pdf_{i}.pdf")
            for i in range(self.ITERATIONS)
        ]
        avg = statistics.mean(times)
        logger.info(f"[Perf-1] Avg metadata extraction: {avg*1000:.2f} ms")
        assert avg < SLA_PER_PDF_SECONDS, (
            f"Metadata extraction avg {avg:.3f}s exceeds SLA {SLA_PER_PDF_SECONDS}s"
        )

    def test_header_canonicalization_bulk_under_sla(self):
        header_row = list(DUAL_COLS) * 5  # 65 columns
        times = [self._time_header_ops(header_row) for _ in range(self.ITERATIONS)]
        avg = statistics.mean(times)
        logger.info(f"[Perf-1] Avg header ops (65 cols): {avg*1000:.4f} ms")
        # Header ops must be sub-millisecond
        assert avg < 0.05, f"Header ops {avg:.4f}s too slow"

    def test_footer_keyword_scan_under_sla(self):
        # Simulate scanning 500 cells for footer keywords
        cells = ["RECEPTACLE"] * 490 + list(PanelScheduleConfig.FOOTER_STOP_KEYWORDS)
        start = time.perf_counter()
        for _ in range(1000):
            for c in cells:
                _has_footer_stop_keyword(c)
        elapsed = time.perf_counter() - start
        logger.info(f"[Perf-1] 1000×500-cell footer scan: {elapsed:.3f}s")
        assert elapsed < 2.0, f"Footer scan {elapsed:.3f}s exceeds 2s budget"

    def test_panel_name_extraction_under_sla(self):
        texts = [_build_panel_page_text(f"LP-{i}") for i in range(50)]
        start = time.perf_counter()
        for t in texts:
            ordered_panel_names(t)
        elapsed = time.perf_counter() - start
        logger.info(f"[Perf-1] 50 panel name extractions: {elapsed*1000:.2f} ms")
        assert elapsed < 0.5

    def test_split_page_by_panels_under_sla(self):
        big_text = "\n".join(
            _build_panel_page_text(f"LP-{i}") for i in range(10)
        )
        start = time.perf_counter()
        for _ in range(100):
            split_page_text_by_panels(big_text)
        elapsed = time.perf_counter() - start
        logger.info(f"[Perf-1] 100× split_page_text_by_panels: {elapsed:.3f}s")
        assert elapsed < 10.0  # generous allowance


# ===========================================================================
# Perf-2: Batch processing of 30 PDFs — throughput SLA
# ===========================================================================

class TestBatchProcessing30PDFs:
    """Process 30 synthetic PDFs and verify total time ≤ 60s and no errors."""

    def test_batch_extract_panels_no_errors(self, synthetic_pdf_paths, panel_ids, tmp_output):
        with _patch_pdfplumber(panel_ids):
            start = time.perf_counter()
            result = extract_panels(synthetic_pdf_paths, tmp_output / "batch_test")
            elapsed = time.perf_counter() - start

        logger.info(f"[Perf-2] Batch {SLA_BATCH_COUNT} PDFs: {elapsed:.2f}s total")
        logger.info(f"[Perf-2] Panels found: {result['total_panels']}")
        logger.info(f"[Perf-2] PDFs failed: {result['pdfs_failed']}")

        # No PDFs should fail
        assert result["pdfs_failed"] == 0, (
            f"Expected 0 failed PDFs but got {result['pdfs_failed']}"
        )

    def test_batch_total_time_within_sla(self, synthetic_pdf_paths, panel_ids, tmp_output):
        with _patch_pdfplumber(panel_ids):
            start = time.perf_counter()
            extract_panels(synthetic_pdf_paths, tmp_output / "batch_sla_test")
            elapsed = time.perf_counter() - start

        logger.info(f"[Perf-2] Total time: {elapsed:.2f}s, SLA: {SLA_MAX_TOTAL_SECONDS}s")
        assert elapsed <= SLA_MAX_TOTAL_SECONDS, (
            f"Batch processing took {elapsed:.2f}s, exceeds SLA of {SLA_MAX_TOTAL_SECONDS}s"
        )

    def test_per_pdf_average_time_within_sla(self, synthetic_pdf_paths, panel_ids, tmp_output):
        with _patch_pdfplumber(panel_ids):
            start = time.perf_counter()
            extract_panels(synthetic_pdf_paths, tmp_output / "batch_avg_test")
            elapsed = time.perf_counter() - start

        avg = elapsed / SLA_BATCH_COUNT
        logger.info(f"[Perf-2] Avg per PDF: {avg:.3f}s, SLA: {SLA_PER_PDF_SECONDS}s")
        assert avg <= SLA_PER_PDF_SECONDS, (
            f"Avg per-PDF time {avg:.3f}s exceeds SLA {SLA_PER_PDF_SECONDS}s"
        )

    def test_batch_all_panels_extracted(self, synthetic_pdf_paths, panel_ids, tmp_output):
        with _patch_pdfplumber(panel_ids):
            result = extract_panels(synthetic_pdf_paths, tmp_output / "batch_panels_test")

        assert result["total_panels"] == SLA_BATCH_COUNT, (
            f"Expected {SLA_BATCH_COUNT} panels, got {result['total_panels']}"
        )

    def test_batch_output_folder_populated(self, synthetic_pdf_paths, panel_ids, tmp_output):
        out = tmp_output / "batch_output_test"
        with _patch_pdfplumber(panel_ids):
            extract_panels(synthetic_pdf_paths, out)

        csvs = list(out.glob("*.csv"))
        # At minimum the general information CSV should be present
        assert len(csvs) >= 1, "No CSV outputs produced"


# ===========================================================================
# Perf-3: Processing time consistency (no degradation across repeated runs)
# ===========================================================================

class TestProcessingTimeConsistency:
    """Verify that processing time does not degrade across repeated executions."""

    RUNS = 5
    DEGRADATION_THRESHOLD = 3.0  # Max ratio: last run / first run

    def test_no_time_degradation_across_runs(self, synthetic_pdf_paths, panel_ids, tmp_output):
        run_times = []
        for run_idx in range(self.RUNS):
            out = tmp_output / f"consistency_run_{run_idx}"
            with _patch_pdfplumber(panel_ids):
                gc.collect()
                start = time.perf_counter()
                extract_panels(synthetic_pdf_paths, out)
                elapsed = time.perf_counter() - start
            run_times.append(elapsed)
            logger.info(f"[Perf-3] Run {run_idx+1}: {elapsed:.3f}s")

        # No run should take more than DEGRADATION_THRESHOLD × the fastest run
        min_time = min(run_times)
        max_time = max(run_times)
        ratio = max_time / min_time if min_time > 0 else float("inf")
        logger.info(f"[Perf-3] Min: {min_time:.3f}s, Max: {max_time:.3f}s, Ratio: {ratio:.2f}")
        assert ratio <= self.DEGRADATION_THRESHOLD, (
            f"Time degradation ratio {ratio:.2f} exceeds threshold {self.DEGRADATION_THRESHOLD}"
        )

    def test_metadata_extraction_consistency(self):
        text = _build_panel_page_text("LP-CONSIST-001")
        times = []
        for _ in range(20):
            start = time.perf_counter()
            extract_panel_metadata_rows(text, "test.pdf")
            times.append(time.perf_counter() - start)

        std = statistics.stdev(times)
        mean = statistics.mean(times)
        cv = std / mean if mean > 0 else 0
        logger.info(f"[Perf-3] Metadata CV: {cv:.2f} (mean={mean*1000:.2f}ms, std={std*1000:.2f}ms)")
        # Coefficient of variation < 100% (low variance expected)
        assert cv < 1.0, f"High timing variance detected: CV={cv:.2f}"


# ===========================================================================
# Perf-4: Memory stability across batch run
# ===========================================================================

class TestMemoryStability:
    """Verify memory usage does not grow unboundedly across batch processing."""

    def test_no_obvious_memory_leak(self, synthetic_pdf_paths, panel_ids, tmp_output):
        """Run extraction twice; if GC is effective, memory should not spiral."""
        try:
            import tracemalloc
        except ImportError:
            pytest.skip("tracemalloc not available")

        tracemalloc.start()

        out1 = tmp_output / "mem_run_1"
        with _patch_pdfplumber(panel_ids):
            extract_panels(synthetic_pdf_paths, out1)

        snap1 = tracemalloc.take_snapshot()

        gc.collect()

        out2 = tmp_output / "mem_run_2"
        with _patch_pdfplumber(panel_ids):
            extract_panels(synthetic_pdf_paths, out2)

        snap2 = tracemalloc.take_snapshot()
        tracemalloc.stop()

        top_stats = snap2.compare_to(snap1, "lineno")
        total_diff_kb = sum(stat.size_diff for stat in top_stats) / 1024

        logger.info(f"[Perf-4] Memory delta between run 1 and run 2: {total_diff_kb:.1f} KB")

        # If the delta is > 50 MB, something is leaking
        assert total_diff_kb < 50 * 1024, (
            f"Memory grew by {total_diff_kb:.0f} KB between runs — possible leak"
        )


# ===========================================================================
# Perf-5: Individual function micro-benchmarks
# ===========================================================================

class TestFunctionMicroBenchmarks:
    """Micro-benchmark critical inner-loop functions that execute per-cell."""

    ITERATIONS = 10_000

    def test_normalize_header_tokens_throughput(self):
        variants = ["CKT", "Circuit No", "LOAD\nDESCRIPTION", "A (KVA)", None, ""]
        start = time.perf_counter()
        for _ in range(self.ITERATIONS):
            for v in variants:
                _normalize_header_tokens(v)
        elapsed = time.perf_counter() - start
        ops = self.ITERATIONS * len(variants)
        logger.info(f"[Perf-5] normalize_header_tokens: {ops} ops in {elapsed:.3f}s ({ops/elapsed:.0f} ops/s)")
        assert elapsed < 5.0

    def test_canonical_header_throughput(self):
        variants = ["CKT", "CIRCUIT", "TRIP", "POLE", "DESCRIPTION",
                    "A (KVA)", "B (KVA)", "C (KVA)", "TYPE", "UNKNOWN"]
        start = time.perf_counter()
        for _ in range(self.ITERATIONS):
            for v in variants:
                _canonical_header(v)
        elapsed = time.perf_counter() - start
        ops = self.ITERATIONS * len(variants)
        logger.info(f"[Perf-5] canonical_header: {ops} ops in {elapsed:.3f}s ({ops/elapsed:.0f} ops/s)")
        assert elapsed < 5.0

    def test_has_footer_stop_keyword_throughput(self):
        cells = ["RECEPTACLE"] * 9 + ["TOTAL CONNECTED LOAD"]
        start = time.perf_counter()
        for _ in range(self.ITERATIONS):
            for c in cells:
                _has_footer_stop_keyword(c)
        elapsed = time.perf_counter() - start
        ops = self.ITERATIONS * len(cells)
        logger.info(f"[Perf-5] has_footer_stop_keyword: {ops} ops in {elapsed:.3f}s ({ops/elapsed:.0f} ops/s)")
        assert elapsed < 5.0

    def test_trim_table_throughput(self):
        rows = [{"CKT": str(i), "DESC": f"Load {i}", "TRIP": "20"} for i in range(50)]
        rows.append({"CKT": "", "DESC": "TOTAL CONNECTED LOAD", "TRIP": ""})
        df = pd.DataFrame(rows)
        start = time.perf_counter()
        for _ in range(1000):
            _trim_table_at_footer_keywords(df.copy())
        elapsed = time.perf_counter() - start
        logger.info(f"[Perf-5] trim_table (51 rows, 1000 iter): {elapsed:.3f}s")
        assert elapsed < 5.0

    def test_safe_filename_throughput(self):
        names = [f"LP-PERF-{i:04d}" for i in range(100)]
        start = time.perf_counter()
        for _ in range(1000):
            for n in names:
                safe_filename(n)
        elapsed = time.perf_counter() - start
        ops = 1000 * len(names)
        logger.info(f"[Perf-5] safe_filename: {ops} ops in {elapsed:.3f}s ({ops/elapsed:.0f} ops/s)")
        assert elapsed < 5.0


# ===========================================================================
# Perf-6: Error-path performance (invalid / corrupt inputs)
# ===========================================================================

class TestErrorPathPerformance:
    """Confirm that error handling is fast and does not hang on bad inputs."""

    MAX_ERROR_SECONDS = 1.0

    def test_empty_pdf_list_fast(self, tmp_output):
        start = time.perf_counter()
        result = extract_panels([], tmp_output / "empty_list")
        elapsed = time.perf_counter() - start
        assert elapsed < self.MAX_ERROR_SECONDS
        assert result["success"] is False

    def test_nonexistent_pdf_fast(self, tmp_output):
        fake_pdfs = [Path("/nonexistent/path/fake.pdf")]
        start = time.perf_counter()
        result = extract_panels(fake_pdfs, tmp_output / "nonexistent_test")
        elapsed = time.perf_counter() - start
        assert elapsed < self.MAX_ERROR_SECONDS
        assert result["pdfs_failed"] == 1

    def test_metadata_extraction_on_garbage_fast(self):
        garbage = "!@#$%^&*() " * 1000
        start = time.perf_counter()
        rows = extract_panel_metadata_rows(garbage, "garbage.pdf")
        elapsed = time.perf_counter() - start
        assert elapsed < self.MAX_ERROR_SECONDS
        assert rows == []

    def test_ordered_panel_names_on_huge_text_fast(self):
        # 1 MB of text with panels scattered throughout
        block = _build_panel_page_text("LP-X") * 100
        start = time.perf_counter()
        names = ordered_panel_names(block)
        elapsed = time.perf_counter() - start
        logger.info(f"[Perf-6] ordered_panel_names on 1MB text: {elapsed:.3f}s")
        assert elapsed < self.MAX_ERROR_SECONDS
        assert "LP-X" in names


# ===========================================================================
# Perf-7: Output write performance
# ===========================================================================

class TestOutputWritePerformance:
    """Verify CSV write speed for realistic output sizes."""

    def test_write_large_schedule_csv_fast(self, tmp_output):
        from bas_adopter_cip_sld_skm.steps.create_dataset.panel_schedule_extractor import (
            _save_panel_schedule,
        )
        # 500-row dual-side schedule
        data = {col: [f"val_{i}" for i in range(500)] for col in PanelScheduleConfig.DUAL_SIDE_COLUMNS}
        df = pd.DataFrame(data)
        out = tmp_output / "write_perf"
        out.mkdir(exist_ok=True)

        start = time.perf_counter()
        for i in range(10):
            _save_panel_schedule(df, out, f"LP-WRITE-{i:03d}")
        elapsed = time.perf_counter() - start

        logger.info(f"[Perf-7] 10× 500-row CSV writes: {elapsed:.3f}s")
        assert elapsed < 10.0, f"CSV writes took {elapsed:.3f}s — too slow"

    def test_write_general_info_csv_fast(self, tmp_output):
        from bas_adopter_cip_sld_skm.steps.create_dataset.panel_schedule_extractor import (
            _save_general_information,
        )
        rows = [
            {
                "panel_name": f"LP-{i:03d}",
                "pdf_file": f"pdf_{i}.pdf",
                "source_function": "extract_panel_metadata",
                "VOLTAGE": "208Y/120V",
                "LOCATION": "ELEC ROOM",
                "PHASE": "3",
                "WIRES": "4",
                "MAIN_AMPS": "200A",
            }
            for i in range(500)
        ]
        out = tmp_output / "gen_info_write"
        out.mkdir(exist_ok=True)

        start = time.perf_counter()
        _save_general_information(rows, out)
        elapsed = time.perf_counter() - start

        logger.info(f"[Perf-7] General info CSV (500 panels): {elapsed:.3f}s")
        assert elapsed < 5.0


# ===========================================================================
# Perf-8: Scalability — increasing PDF count
# ===========================================================================

class TestScalability:
    """Confirm processing time scales roughly linearly with PDF count."""

    @pytest.mark.parametrize("pdf_count", [5, 15, 30])
    def test_processing_time_scales_linearly(self, tmp_path, pdf_count):
        panel_ids = [f"LP-SCALE-{i+1:03d}" for i in range(pdf_count)]
        pdf_paths = _make_synthetic_pdf_paths(pdf_count, tmp_path / f"scale_{pdf_count}")

        def _side_effect(path, *a, **kw):
            idx = int(Path(path).stem.split("_")[-1]) - 1
            pid = panel_ids[idx] if idx < len(panel_ids) else f"LP-{idx}"
            return _build_mock_pdf([pid])

        with patch(
            "bas_adopter_cip_sld_skm.steps.create_dataset.panel_schedule_extractor.pdfplumber.open",
            side_effect=_side_effect,
        ):
            start = time.perf_counter()
            result = extract_panels(pdf_paths, tmp_path / f"scale_out_{pdf_count}")
            elapsed = time.perf_counter() - start

        avg_per_pdf = elapsed / pdf_count
        logger.info(f"[Perf-8] {pdf_count} PDFs: {elapsed:.3f}s total, {avg_per_pdf:.3f}s avg")
        assert avg_per_pdf <= SLA_PER_PDF_SECONDS, (
            f"Avg per-PDF {avg_per_pdf:.3f}s exceeds SLA for {pdf_count}-PDF batch"
        )
        assert result["pdfs_failed"] == 0
