"""`scene3_analysis`: one `oc-analysis` job from Python, as the app runs it.

None of this needs Optiland.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

import optiland_canvas as oc

DEFAULT = Path(__file__).parent / "data" / "browser-default.ocanvas"
REQUEST = {"kind": "detectorStats", "rays": 4096, "passes": 16}


def _doc() -> dict:
    return json.loads(DEFAULT.read_text(encoding="utf-8"))


def test_detector_stats_gives_the_envelope_and_every_line_number():
    r = oc.scene3_analysis(_doc(), REQUEST)
    assert r["kind"] == "detectorStats"
    assert r["sampling"]["passes"] == 16
    (det,) = r["result"]["detectors"]
    assert det["hits"] > 0
    line = det["lines"][0]
    for key in ("lambdaUm", "hits", "flux", "centroidUv", "rmsUv", "bestFocusMm"):
        assert key in line, key


def test_the_same_request_gives_the_same_result_in_threads():
    doc = _doc()
    first = oc.scene3_analysis(doc, REQUEST)
    with ThreadPoolExecutor(max_workers=3) as pool:
        again = list(pool.map(lambda _: oc.scene3_analysis(doc, json.dumps(REQUEST)), range(3)))
    assert all(a == first for a in again)


def test_a_request_this_build_cannot_run_is_refused():
    with pytest.raises(ValueError, match="unknown analysis kind"):
        oc.scene3_analysis(_doc(), {"kind": "no-such-analysis"})
