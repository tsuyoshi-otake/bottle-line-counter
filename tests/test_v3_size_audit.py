"""The advertised 5000-byte boundary must not silently become 5 KiB."""
import hashlib

import pytest

from scripts.audit_v3_size import inspect


@pytest.mark.parametrize("size,accepted", [(0, False), (4999, True), (5000, True), (5001, False), (5120, False)])
def test_exact_decimal_byte_boundary(tmp_path, size, accepted):
    model = tmp_path / "synthetic.bin"
    model.write_bytes(b"x" * size)
    report = inspect(model)
    assert report["model"]["bytes"] == size
    assert report["byte_gate_pass"] is accepted
    assert report["full_compliance_pass"] is (None if accepted else False)
    assert report["accuracy_measured"] is False


def test_no_model_is_unmeasured_not_zero_byte_success():
    report = inspect(None)
    assert report["status"] == "not_measured"
    assert report["model"] is None and report["byte_gate_pass"] is None


@pytest.mark.parametrize("ranges", [[(0, 4), (5, 5)], [(0, 6), (5, 5)], [(0, 11)]])
def test_layout_rejects_gap_overlap_and_overrun(tmp_path, ranges):
    model = tmp_path / "synthetic.bin"
    model.write_bytes(b"0123456789")
    layout = {"model_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
              "sections": [{"name": str(i), "offset": offset, "bytes": count}
                           for i, (offset, count) in enumerate(ranges)]}
    report = inspect(model, layout=layout)
    assert report["byte_gate_pass"] is True
    assert report["layout_check"]["status"] == "fail"
    assert report["full_compliance_pass"] is False


def test_complete_layout_does_not_certify_hidden_parameter_absence(tmp_path):
    model = tmp_path / "synthetic.bin"
    model.write_bytes(b"0123456789")
    layout = {"model_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
              "sections": [{"name": "header", "offset": 0, "bytes": 4},
                           {"name": "payload", "offset": 4, "bytes": 6}]}
    report = inspect(model, layout=layout)
    assert report["layout_check"]["status"] == "pass"
    assert report["full_compliance_pass"] is None
    assert report["runtime_dependency_audit"] == "not_performed_by_generic_precheck"
