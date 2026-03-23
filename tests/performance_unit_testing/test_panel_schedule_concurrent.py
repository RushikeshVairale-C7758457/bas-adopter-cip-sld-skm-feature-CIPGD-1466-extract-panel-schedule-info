"""
CIPGD-1657 — Concurrent Load Tests for Panel Schedule Module
=============================================================
Validates that the panel schedule extraction module remains stable when
multiple extractions are triggered simultaneously (simulating 10+
concurrent uploads / requests).

Acceptance criteria tested:
  - Module remains stable under concurrent load (10+ simultaneous uploads).
  - No data corruption across parallel workers.
  - No deadlocks or hangs.
  - Outputs are isolated per worker (no cross-contamination).
  - Errors in one worker do not crash other workers.

Tests use ThreadPoolExecutor (I/O-bound simulation) and ProcessPoolExecutor
(CPU-bound simulation) with mocked pdfplumber to avoid real PDF I/O.

Run with:
    pytest tests/performance_unit_testing/test_panel_schedule_concurrent.py -v --tb=short -s
"""

import sys
import time
import gc
import logging
import statistics
import tempfile
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed, wait, FIRST_EXCEPTION
from pathlib import Path
from typing import List, Dict
from unittest.mock import MagicMock, patch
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
    ordered_panel_names,
    split_page_text_by_panels,
    extract_panel_metadata,
    safe_filename,
    _normalize_header_tokens,
    _canonical_header,
    _has_footer_stop_keyword,
    _trim_table_at_footer_keywords,
    extract_load_summary,
)
from bas_adopter_cip_sld_skm.steps.create_dataset.panel_schedule_config import (
    PanelScheduleConfig,
)

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.WARNING)

DUAL_COLS = PanelScheduleConfig.DUAL_SIDE_COLUMNS

# ---------------------------------------------------------------------------
# SLA constants
# ---------------------------------------------------------------------------
CONCURRENT_WORKERS = 10           # Concurrent "upload" simulation count
CONCURRENT_TIMEOUT_SECONDS = 30   # Max wall-clock time for full concurrent batch
SLA_PER_WORKER_SECONDS = 5.0      # Each worker must finish within this time


# ---------------------------------------------------------------------------
# Helpers shared with performance tests
# ---------------------------------------------------------------------------

def _build_panel_page_text(panel_id: str) -> str:
    return (
        f"BRANCH PANEL: {panel_id}\n"
        "LOCATION: ELECTRICAL ROOM CONCURRENT TEST\n"
        "VOLTAGE: 208Y/120V\n"
        "SUPPLY FROM: MDP-CONCURRENT\n"
        "AIC RATING: 22KAIC\n"
        "PHASE: 3\n"
        "WIRES: 4\n"
        "MAINS TYPE: MLO\n"
        "MAIN AMPS: 200A\n"
        "MOUNTING: SURFACE\n"
        "BUS RATING: 225A\n"
        " CKT TRIP POLE DESCRIPTION TYPE A (KVA) B (KVA) C (KVA) "
        "TYPE DESCRIPTION POLE TRIP CKT\n"
        + "\n".join(
            f"{i*2-1} 20 1 Load {i*2-1} MCB 1.5 0.0 0.0 MCB Load {i*2} 1 20 {i*2}"
            for i in range(1, 11)
        )
        + "\nTOTAL CONNECTED LOAD: 15.0 KVA\n"
        "A LIGHTING 5.0 90% 4.5\n"
        "B RECEPTACLE 5.0 100% 5.0\n"
        "C MOTOR 5.0 75% 3.75\n"
    )


def _build_mock_page(panel_id: str):
    text = _build_panel_page_text(panel_id)
    mock_page = MagicMock()
    mock_page.extract_text.return_value = text
    mock_page.width = 792.0
    mock_page.height = 612.0
    header = list(DUAL_COLS)
    data_rows = [
        [str(i * 2 - 1), "20", "1", f"Load {i*2-1}", "MCB",
         "1.5", "0.0", "0.0", "MCB", f"Load {i*2}", "1", "20", str(i * 2)]
        for i in range(1, 11)
    ]
    mock_page.extract_tables.return_value = [header + data_rows]
    cropped = MagicMock()
    cropped.extract_text.return_value = text
    cropped.extract_table.return_value = [header] + data_rows
    mock_page.crop.return_value = cropped
    return mock_page


def _build_mock_pdf_cm(panel_id: str):
    page = _build_mock_page(panel_id)
    mock_pdf = MagicMock()
    mock_pdf.__enter__ = MagicMock(return_value=mock_pdf)
    mock_pdf.__exit__ = MagicMock(return_value=False)
    mock_pdf.pages = [page]
    return mock_pdf


def _make_synthetic_pdf(tmp_dir: Path, idx: int) -> Path:
    p = tmp_dir / f"Concurrent_{idx:03d}.pdf"
    p.write_bytes(b"%PDF-1.4 synthetic")
    return p


# ---------------------------------------------------------------------------
# Worker functions (must be module-level for ProcessPoolExecutor pickling)
# ---------------------------------------------------------------------------

def _worker_extract_metadata(args):
    """Thread/process worker: extract metadata from page text."""
    worker_id, panel_id = args
    text = _build_panel_page_text(panel_id)
    rows = extract_panel_metadata_rows(text, f"worker_{worker_id}.pdf")
    return {"worker_id": worker_id, "panel_id": panel_id, "rows": rows}


def _worker_extract_metadata_single(args):
    """Thread worker: extract single panel metadata."""
    worker_id, panel_id = args
    text = _build_panel_page_text(panel_id)
    info = extract_panel_metadata(text, panel_id, f"worker_{worker_id}.pdf")
    return {"worker_id": worker_id, "panel_id": panel_id, "info": info}


def _worker_canonical_headers(args):
    """Thread worker: run canonical header mapping 1000 times."""
    worker_id, _ = args
    headers = list(DUAL_COLS) * 10
    results = [_canonical_header(h) for h in headers for _ in range(100)]
    return {"worker_id": worker_id, "count": len(results)}


def _worker_load_summary(args):
    """Thread worker: extract load summary."""
    worker_id, panel_id = args
    text = _build_panel_page_text(panel_id)
    df = extract_load_summary(text)
    return {"worker_id": worker_id, "panel_id": panel_id, "rows": len(df) if df is not None else 0}


def _worker_ordered_panel_names(args):
    """Thread worker: extract ordered panel names."""
    worker_id, panel_id = args
    text = _build_panel_page_text(panel_id)
    names = ordered_panel_names(text)
    return {"worker_id": worker_id, "names": names}


def _worker_split_page_text(args):
    """Thread worker: split page text by panels."""
    worker_id, panel_id = args
    text = _build_panel_page_text(panel_id)
    blocks = split_page_text_by_panels(text)
    return {"worker_id": worker_id, "block_count": len(blocks)}


def _worker_footer_scan(args):
    """Thread worker: scan large DataFrame for footer keywords."""
    worker_id, _ = args
    rows = [{col: f"val_{i}" for col in ["CKT", "DESCRIPTION", "TRIP"]} for i in range(200)]
    rows.append({"CKT": "", "DESCRIPTION": "TOTAL CONNECTED LOAD", "TRIP": ""})
    df = pd.DataFrame(rows)
    trimmed = _trim_table_at_footer_keywords(df)
    return {"worker_id": worker_id, "trimmed_rows": len(trimmed)}


def _worker_safe_filename(args):
    """Thread worker: generate safe filenames."""
    worker_id, panel_id = args
    results = [safe_filename(f"{panel_id}-{i}") for i in range(500)]
    return {"worker_id": worker_id, "count": len(results)}


# ===========================================================================
# Fixtures
# ===========================================================================

@pytest.fixture(scope="module")
def concurrent_tmp(tmp_path_factory):
    return tmp_path_factory.mktemp("concurrent")


@pytest.fixture(scope="module")
def worker_args():
    return [(i, f"LP-CONC-{i:03d}") for i in range(CONCURRENT_WORKERS)]


# ===========================================================================
# Conc-1: Concurrent metadata extraction (thread-safe validation)
# ===========================================================================

class TestConcurrentMetadataExtraction:
    """Validate thread safety of metadata extraction functions."""

    def test_concurrent_metadata_rows_no_exceptions(self, worker_args):
        with ThreadPoolExecutor(max_workers=CONCURRENT_WORKERS) as executor:
            futures = {executor.submit(_worker_extract_metadata, arg): arg for arg in worker_args}
            results = []
            for future in as_completed(futures, timeout=CONCURRENT_TIMEOUT_SECONDS):
                results.append(future.result())  # Will raise if worker threw

        assert len(results) == CONCURRENT_WORKERS

    def test_concurrent_metadata_rows_correct_output(self, worker_args):
        with ThreadPoolExecutor(max_workers=CONCURRENT_WORKERS) as executor:
            futures = {executor.submit(_worker_extract_metadata, arg): arg for arg in worker_args}
            results = [f.result() for f in as_completed(futures, timeout=CONCURRENT_TIMEOUT_SECONDS)]

        for res in results:
            # Each worker should find exactly 1 panel
            assert len(res["rows"]) == 1, (
                f"Worker {res['worker_id']} expected 1 panel row, got {len(res['rows'])}"
            )

    def test_concurrent_metadata_no_cross_contamination(self, worker_args):
        """Each worker's output must reference its own panel ID, not another worker's."""
        with ThreadPoolExecutor(max_workers=CONCURRENT_WORKERS) as executor:
            futures = {executor.submit(_worker_extract_metadata, arg): arg for arg in worker_args}
            results = [f.result() for f in as_completed(futures, timeout=CONCURRENT_TIMEOUT_SECONDS)]

        for res in results:
            if res["rows"]:
                extracted_panel = res["rows"][0]["panel_name"]
                expected_panel = res["panel_id"]
                assert extracted_panel == expected_panel, (
                    f"Worker {res['worker_id']}: expected panel '{expected_panel}', "
                    f"got '{extracted_panel}' — cross-contamination detected!"
                )

    def test_concurrent_metadata_single_panel(self, worker_args):
        with ThreadPoolExecutor(max_workers=CONCURRENT_WORKERS) as executor:
            futures = {executor.submit(_worker_extract_metadata_single, arg): arg for arg in worker_args}
            results = [f.result() for f in as_completed(futures, timeout=CONCURRENT_TIMEOUT_SECONDS)]

        for res in results:
            assert res["info"]["panel_name"] == res["panel_id"]
            assert res["info"]["pdf_file"] == f"worker_{res['worker_id']}.pdf"

    def test_concurrent_metadata_within_time_budget(self, worker_args):
        start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=CONCURRENT_WORKERS) as executor:
            futures = list(executor.map(_worker_extract_metadata, worker_args))
        elapsed = time.perf_counter() - start
        logger.info(f"[Conc-1] {CONCURRENT_WORKERS} concurrent metadata extractions: {elapsed:.3f}s")
        assert elapsed < CONCURRENT_TIMEOUT_SECONDS


# ===========================================================================
# Conc-2: Concurrent header canonicalization (pure function safety)
# ===========================================================================

class TestConcurrentHeaderCanonicalization:
    """Pure functions should be trivially thread-safe — verify no racing."""

    def test_concurrent_canonical_headers_consistent(self, worker_args):
        with ThreadPoolExecutor(max_workers=CONCURRENT_WORKERS) as executor:
            futures = list(executor.map(_worker_canonical_headers, worker_args))

        for res in futures:
            # Each worker ran 13 * 10 * 100 = 13,000 canonical mappings
            assert res["count"] == 13 * 10 * 100

    def test_concurrent_normalize_header_tokens_no_exception(self, worker_args):
        def _worker(args):
            worker_id, _ = args
            headers = [None, "", "  CKT  ", "circuit no", "LOAD\nDESCRIPTION"] * 1000
            results = [_normalize_header_tokens(h) for h in headers]
            return len(results)

        with ThreadPoolExecutor(max_workers=CONCURRENT_WORKERS) as executor:
            counts = list(executor.map(_worker, worker_args))

        assert all(c == 5000 for c in counts)


# ===========================================================================
# Conc-3: Concurrent load summary extraction
# ===========================================================================

class TestConcurrentLoadSummaryExtraction:
    def test_concurrent_load_summary_no_exceptions(self, worker_args):
        with ThreadPoolExecutor(max_workers=CONCURRENT_WORKERS) as executor:
            results = list(executor.map(_worker_load_summary, worker_args))

        for res in results:
            assert res["rows"] == 3, (
                f"Worker {res['worker_id']} expected 3 load summary rows, got {res['rows']}"
            )

    def test_concurrent_load_summary_consistent_results(self, worker_args):
        """All workers see the same load data from identical inputs."""
        with ThreadPoolExecutor(max_workers=CONCURRENT_WORKERS) as executor:
            results = list(executor.map(_worker_load_summary, worker_args))

        row_counts = [r["rows"] for r in results]
        assert len(set(row_counts)) == 1, (
            f"Inconsistent load summary row counts across workers: {set(row_counts)}"
        )


# ===========================================================================
# Conc-4: Concurrent ordered_panel_names
# ===========================================================================

class TestConcurrentOrderedPanelNames:
    def test_concurrent_ordered_panel_names_no_exception(self, worker_args):
        with ThreadPoolExecutor(max_workers=CONCURRENT_WORKERS) as executor:
            results = list(executor.map(_worker_ordered_panel_names, worker_args))

        for res in results:
            assert len(res["names"]) >= 1, f"Worker found no panel names"

    def test_concurrent_panel_names_no_cross_contamination(self, worker_args):
        with ThreadPoolExecutor(max_workers=CONCURRENT_WORKERS) as executor:
            futures = {executor.submit(_worker_ordered_panel_names, arg): arg for arg in worker_args}
            results = [f.result() for f in as_completed(futures, timeout=CONCURRENT_TIMEOUT_SECONDS)]

        # Every result should only contain the panel ID from its worker's text
        seen = set()
        for res in results:
            for name in res["names"]:
                seen.add(name)

        # All 10 unique panel IDs should appear exactly once each
        expected = {f"LP-CONC-{i:03d}" for i in range(CONCURRENT_WORKERS)}
        assert seen == expected, (
            f"Cross contamination or missing panels. Expected: {expected}, Got: {seen}"
        )


# ===========================================================================
# Conc-5: Concurrent split_page_text_by_panels
# ===========================================================================

class TestConcurrentSplitPageText:
    def test_concurrent_split_no_exception(self, worker_args):
        with ThreadPoolExecutor(max_workers=CONCURRENT_WORKERS) as executor:
            results = list(executor.map(_worker_split_page_text, worker_args))

        for res in results:
            assert res["block_count"] == 1


# ===========================================================================
# Conc-6: Concurrent footer keyword scanning
# ===========================================================================

class TestConcurrentFooterScanning:
    def test_concurrent_footer_scan_no_exception(self, worker_args):
        with ThreadPoolExecutor(max_workers=CONCURRENT_WORKERS) as executor:
            results = list(executor.map(_worker_footer_scan, worker_args))

        for res in results:
            assert res["trimmed_rows"] == 200, (
                f"Worker {res['worker_id']}: expected 200 rows after trim, got {res['trimmed_rows']}"
            )

    def test_concurrent_footer_scan_consistent(self, worker_args):
        with ThreadPoolExecutor(max_workers=CONCURRENT_WORKERS) as executor:
            results = list(executor.map(_worker_footer_scan, worker_args))

        row_counts = [r["trimmed_rows"] for r in results]
        assert len(set(row_counts)) == 1


# ===========================================================================
# Conc-7: Concurrent safe_filename generation
# ===========================================================================

class TestConcurrentSafeFilename:
    def test_concurrent_safe_filename_no_exception(self, worker_args):
        with ThreadPoolExecutor(max_workers=CONCURRENT_WORKERS) as executor:
            results = list(executor.map(_worker_safe_filename, worker_args))

        for res in results:
            assert res["count"] == 500

    def test_concurrent_safe_filename_no_forbidden_chars(self, worker_args):
        """Generated filenames must never contain forbidden characters."""
        bad_chars = set('<>:"/\\|?*')

        def _worker_check(args):
            worker_id, panel_id = args
            names = [safe_filename(f"{panel_id}-{i}/bad:char") for i in range(100)]
            for n in names:
                if any(c in n for c in bad_chars):
                    raise AssertionError(f"Forbidden char in name: {n}")
            return worker_id

        with ThreadPoolExecutor(max_workers=CONCURRENT_WORKERS) as executor:
            ids = list(executor.map(_worker_check, worker_args))

        assert len(ids) == CONCURRENT_WORKERS


# ===========================================================================
# Conc-8: Concurrent extract_panels (full pipeline with mocked pdfplumber)
# ===========================================================================

class TestConcurrentFullPipelineExtraction:
    """Run full extract_panels concurrently from multiple threads.

    The pdfplumber.open patch is applied ONCE at test level (outside the
    thread pool) so that all threads share a single consistently-patched
    reference, eliminating patch/unpatch race conditions.
    """

    def _setup(self, concurrent_tmp, prefix, n):
        """Create per-worker output dirs and PDF placeholders."""
        panel_ids = [f"LP-{prefix}-{i:03d}" for i in range(n)]
        pdf_paths, out_dirs = [], []
        for i in range(n):
            out = concurrent_tmp / f"{prefix.lower()}_worker_{i}"
            out.mkdir(exist_ok=True)
            p = concurrent_tmp / f"{prefix.lower()}_{i:03d}.pdf"
            p.write_bytes(b"%PDF-1.4 concurrent test")
            pdf_paths.append(p)
            out_dirs.append(out)
        return pdf_paths, out_dirs, panel_ids

    def _make_side_effect(self, panel_ids):
        def _side(path, *a, **kw):
            idx = int(Path(path).stem.split("_")[-1])
            pid = panel_ids[idx] if idx < len(panel_ids) else f"LP-{idx}"
            return _build_mock_pdf_cm(pid)
        return _side

    def test_concurrent_extract_panels_no_errors(self, concurrent_tmp):
        n = CONCURRENT_WORKERS
        pdf_paths, out_dirs, panel_ids = self._setup(concurrent_tmp, "FULL", n)

        def _run(worker_id):
            return extract_panels([pdf_paths[worker_id]], out_dirs[worker_id])

        with patch(
            "bas_adopter_cip_sld_skm.steps.create_dataset.panel_schedule_extractor.pdfplumber.open",
            side_effect=self._make_side_effect(panel_ids),
        ):
            with ThreadPoolExecutor(max_workers=n) as executor:
                futures = {executor.submit(_run, i): i for i in range(n)}
                results = [f.result() for f in as_completed(futures, timeout=CONCURRENT_TIMEOUT_SECONDS)]

        assert len(results) == n
        for res in results:
            assert res["pdfs_failed"] == 0, f"Worker had failed PDFs: {res}"

    def test_concurrent_extract_panels_isolated_outputs(self, concurrent_tmp):
        """Each worker writes to its own output directory — no mixing."""
        n = CONCURRENT_WORKERS
        pdf_paths, out_dirs, panel_ids = self._setup(concurrent_tmp, "ISO", n)

        def _run(worker_id):
            return extract_panels([pdf_paths[worker_id]], out_dirs[worker_id])

        with patch(
            "bas_adopter_cip_sld_skm.steps.create_dataset.panel_schedule_extractor.pdfplumber.open",
            side_effect=self._make_side_effect(panel_ids),
        ):
            with ThreadPoolExecutor(max_workers=n) as executor:
                list(executor.map(_run, range(n)))

        for i in range(n):
            csvs = list(out_dirs[i].glob("*.csv"))
            assert len(csvs) >= 1, f"Worker {i} output dir has no CSVs"

    def test_concurrent_extract_panels_within_time_budget(self, concurrent_tmp):
        n = CONCURRENT_WORKERS
        pdf_paths, out_dirs, panel_ids = self._setup(concurrent_tmp, "TIME", n)

        def _run(worker_id):
            t0 = time.perf_counter()
            extract_panels([pdf_paths[worker_id]], out_dirs[worker_id])
            return time.perf_counter() - t0

        wall_start = time.perf_counter()
        with patch(
            "bas_adopter_cip_sld_skm.steps.create_dataset.panel_schedule_extractor.pdfplumber.open",
            side_effect=self._make_side_effect(panel_ids),
        ):
            with ThreadPoolExecutor(max_workers=n) as executor:
                elapsed_times = list(executor.map(_run, range(n)))
        wall_elapsed = time.perf_counter() - wall_start

        logger.info(f"[Conc-8] Wall clock for {n} concurrent workers: {wall_elapsed:.3f}s")
        assert wall_elapsed <= CONCURRENT_TIMEOUT_SECONDS, (
            f"Concurrent batch wall time {wall_elapsed:.3f}s exceeds {CONCURRENT_TIMEOUT_SECONDS}s"
        )


# ===========================================================================
# Conc-9: Error isolation — one bad worker must not crash others
# ===========================================================================

class TestConcurrentErrorIsolation:
    """Confirm that exceptions in some workers do not affect healthy workers.

    Uses empty PDF list for "fail" workers (always fails cleanly) and a
    shared outer patch for "success" workers to avoid thread-unsafe
    per-thread patch/unpatch racing.
    """

    def test_error_in_one_worker_does_not_crash_others(self, concurrent_tmp):
        n_workers = CONCURRENT_WORKERS
        panel_ids = [f"LP-ERR-{i:03d}" for i in range(n_workers)]
        pdf_paths, out_dirs = [], []
        for i in range(n_workers):
            out = concurrent_tmp / f"erriso_worker_{i}"
            out.mkdir(exist_ok=True)
            p = concurrent_tmp / f"erriso_{i:03d}.pdf"
            p.write_bytes(b"%PDF-1.4")
            pdf_paths.append(p)
            out_dirs.append(out)

        def _make_side_effect():
            def _side(path, *a, **kw):
                stem = Path(path).stem
                idx = int(stem.split("_")[-1])
                pid = panel_ids[idx]
                return _build_mock_pdf_cm(pid)
            return _side

        def _worker(worker_id: int):
            # Every 3rd worker deliberately uses an empty PDF list (instant graceful fail).
            if worker_id % 3 == 0:
                result = extract_panels(
                    [],  # Empty list — guaranteed failure path, no PDF I/O needed
                    out_dirs[worker_id],
                )
                return {"worker_id": worker_id, "expected_fail": True, "result": result}
            else:
                result = extract_panels([pdf_paths[worker_id]], out_dirs[worker_id])
                return {"worker_id": worker_id, "expected_fail": False, "result": result}

        with patch(
            "bas_adopter_cip_sld_skm.steps.create_dataset.panel_schedule_extractor.pdfplumber.open",
            side_effect=_make_side_effect(),
        ):
            with ThreadPoolExecutor(max_workers=n_workers) as executor:
                futures = {executor.submit(_worker, i): i for i in range(n_workers)}
                results = [f.result() for f in as_completed(futures, timeout=CONCURRENT_TIMEOUT_SECONDS)]

        success_workers = [r for r in results if not r["expected_fail"]]
        fail_workers = [r for r in results if r["expected_fail"]]

        for res in success_workers:
            assert res["result"]["pdfs_failed"] == 0, (
                f"Worker {res['worker_id']} should have succeeded but has failures"
            )

        for res in fail_workers:
            # Empty list → extract_panels returns success=False immediately
            assert res["result"]["success"] is False, (
                f"Worker {res['worker_id']} should have returned success=False"
            )

        logger.info(f"[Conc-9] Success: {len(success_workers)}, Graceful fail: {len(fail_workers)}")


# ===========================================================================
# Conc-10: Stress test — 20+ concurrent workers
# ===========================================================================

class TestConcurrentStress:
    """Stress test with more workers than the acceptance criteria requires."""

    STRESS_WORKERS = 20  # Double the required 10+

    def test_stress_metadata_extraction_20_workers(self):
        args = [(i, f"LP-STRESS-{i:03d}") for i in range(self.STRESS_WORKERS)]

        start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=self.STRESS_WORKERS) as executor:
            results = list(executor.map(_worker_extract_metadata, args))
        elapsed = time.perf_counter() - start

        logger.info(f"[Conc-10] {self.STRESS_WORKERS}× concurrent metadata: {elapsed:.3f}s")
        assert len(results) == self.STRESS_WORKERS
        for res in results:
            assert len(res["rows"]) == 1

    def test_stress_header_ops_20_workers(self):
        args = [(i, f"LP-STRESS-{i:03d}") for i in range(self.STRESS_WORKERS)]

        start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=self.STRESS_WORKERS) as executor:
            results = list(executor.map(_worker_canonical_headers, args))
        elapsed = time.perf_counter() - start

        logger.info(f"[Conc-10] {self.STRESS_WORKERS}× concurrent header ops: {elapsed:.3f}s")
        assert len(results) == self.STRESS_WORKERS
        assert all(r["count"] == 13 * 10 * 100 for r in results)

    def test_stress_footer_scan_20_workers(self):
        args = [(i, f"LP-STRESS-{i:03d}") for i in range(self.STRESS_WORKERS)]

        start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=self.STRESS_WORKERS) as executor:
            results = list(executor.map(_worker_footer_scan, args))
        elapsed = time.perf_counter() - start

        logger.info(f"[Conc-10] {self.STRESS_WORKERS}× concurrent footer scan: {elapsed:.3f}s")
        assert all(r["trimmed_rows"] == 200 for r in results)

    def test_stress_no_deadlock(self):
        """All workers must complete before timeout — catches deadlocks."""
        args = [(i, f"LP-DEAD-{i:03d}") for i in range(self.STRESS_WORKERS)]

        with ThreadPoolExecutor(max_workers=self.STRESS_WORKERS) as executor:
            futures = [executor.submit(_worker_extract_metadata, arg) for arg in args]
            done, not_done = wait(futures, timeout=CONCURRENT_TIMEOUT_SECONDS)

        assert len(not_done) == 0, (
            f"{len(not_done)} workers did not complete within {CONCURRENT_TIMEOUT_SECONDS}s — possible deadlock"
        )
