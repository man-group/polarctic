"""
Copyright 2026 Man Group Operations Limited

Use of this software is governed by the Business Source License 1.1 included in the file LICENSE

As of the Change Date specified in that file, in accordance with the Business Source
License, use of this software will be governed by the Apache License, version 2.0.
"""

import logging

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from polarctic import scan_arcticdb

LOGGER_NAME = "polarctic.polarctic"
FALLBACK_MESSAGE = (
    "Predicate translation failed. The filter was not pushed to ArcticDB "
    "and will be applied locally by Polars; this may require more local processing."
)


@pytest.mark.parametrize("setting", [None, "", "0", "true", "1"])
def test_connector_logs_local_filter_fallback(
    setting,
    lmdb_tiny_segment_source,
    sample_data,
    monkeypatch,
    caplog,
):
    """Check optional logging through the public connector API."""
    # Change only the environment flag. Do not replace connector code.
    if setting is None:
        monkeypatch.delenv("POLARCTIC_LOG_FALLBACK", raising=False)
    else:
        monkeypatch.setenv("POLARCTIC_LOG_FALLBACK", setting)

    lib = lmdb_tiny_segment_source.library
    lib.write("data", sample_data)

    # round() works in Polars but is unsupported by the translator
    predicate = pl.col("a").round(0) > 1
    expected = sample_data.filter(predicate)

    # Make sure this filter removes some rows, but not all rows
    assert 0 < expected.height < sample_data.height

    # Save the application's root logging settings
    root = logging.getLogger()
    root_level = root.level
    root_handlers = root.handlers[:]

    # Read and filter through Polarctic
    with caplog.at_level(logging.INFO, logger=LOGGER_NAME):
        actual = scan_arcticdb(lib, "data").filter(predicate).collect()

    # Logging must not change the connector's results
    assert_frame_equal(actual, expected)

    # The connector must leave root logging alone
    assert root.level == root_level
    assert root.handlers == root_handlers

    # Check only messages from the connector module
    records = [
        record for record in caplog.records
        if record.name == LOGGER_NAME
    ]

    if setting == "1":
        assert len(records) == 1
        record = records[0]
        assert record.levelno == logging.INFO
        assert record.getMessage() == FALLBACK_MESSAGE

        # Only fixed text should be logged
        assert record.args == ()
        assert record.exc_info is None
        assert record.stack_info is None
    else:
        assert records == []


@pytest.mark.parametrize("has_predicate", [False, True])
def test_connector_does_not_log_without_fallback(
    has_predicate,
    lmdb_tiny_segment_source,
    sample_data,
    monkeypatch,
    caplog,
):
    """Supported filters and absent filters should stay quiet."""
    monkeypatch.setenv("POLARCTIC_LOG_FALLBACK", "1")

    lib = lmdb_tiny_segment_source.library
    lib.write("data", sample_data)

    with caplog.at_level(logging.INFO, logger=LOGGER_NAME):
        # Start with the public connector API
        query = scan_arcticdb(lib, "data")
        expected = sample_data

        if has_predicate:
            # This comparison is supported by the real translator
            predicate = pl.col("a") > 1
            query = query.filter(predicate)
            expected = sample_data.filter(predicate)

        actual = query.collect()

    assert_frame_equal(actual, expected)

    # Enabling the flag must not log when no fallback happens
    assert not any(
        record.name == LOGGER_NAME for record in caplog.records
    )