"""
Copyright 2026 Man Group Operations Limited

Use of this software is governed by the Business Source License 1.1 included in the file LICENSE

As of the Change Date specified in that file, in accordance with the Business Source
License, use of this software will be governed by the Apache License, version 2.0.
"""

import logging

import polars as pl
import pytest

from polarctic import scan_arcticdb
from tests.utils import override_batch_hint

LOGGER_NAME = "polarctic.polarctic"

@pytest.mark.parametrize("setting", [None, "0", "1"])
@pytest.mark.parametrize("fallback", [True, False])
def test_log_on_fallback(
    lmdb_tiny_segment_source,
    sample_data,
    monkeypatch,
    caplog,
    setting,
    fallback,
):
    """Log fallback by default, unless disabled, and produce no logs for supported filters."""
    if setting is None:
        monkeypatch.delenv("POLARCTIC_LOG_FALLBACK", raising=False)
    else:
        monkeypatch.setenv("POLARCTIC_LOG_FALLBACK", setting)

    lib = lmdb_tiny_segment_source.library
    lib.write("data", sample_data)

    # round() is unsupported by this translator; the plain comparison is supported
    predicate = pl.col("a").round(0) > 1 if fallback else pl.col("a") > 1

    with override_batch_hint(None), caplog.at_level(logging.INFO, logger=LOGGER_NAME):
        scan_arcticdb(lib, "data").filter(predicate).collect()

    records = [
        record
        for record in caplog.records
        if record.name == LOGGER_NAME
        and "fallback" in record.getMessage().lower()
    ]

    should_log = fallback and setting != "0"
    assert len(records) == int(should_log)