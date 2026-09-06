"""Comm-error accounting and the volt/temp sync read.

The sync readers deliberately return cached data when a transaction fails so
that a transient drop does not crash a control loop. These tests pin down the
fact that such a return is *counted*, because an uncounted one is
indistinguishable from a motor that simply did not move.
"""

import logging

import numpy as np
import pytest

from midas_hand_api.actuators import control_table as ct
from midas_hand_api.actuators.comm_stats import CommStats, RateLimitedLogger
from midas_hand_api.actuators.dynamixel_client import DynamixelReader

COMM_SUCCESS = 0
COMM_RX_TIMEOUT = -3001


class FakeOperation:
    """Stands in for the SDK's GroupSyncRead."""

    def __init__(self, values, comm_result=COMM_SUCCESS, available=True):
        self.values = values
        self.comm_result = comm_result
        self.available = available
        self.added = []

    def addParam(self, motor_id):
        self.added.append(motor_id)
        return True

    def fastSyncRead(self):
        return self.comm_result

    def isAvailable(self, motor_id, address, size):
        return self.available

    def getData(self, motor_id, address, size):
        return self.values[motor_id]


class FakeDxl:
    def __init__(self, operation):
        self._operation = operation
        self.COMM_SUCCESS = COMM_SUCCESS

    def GroupSyncRead(self, port_handler, packet_handler, address, size):
        return self._operation


class FakeClient:
    """Minimal client surface used by DynamixelReader."""

    def __init__(self, operation):
        self.dxl = FakeDxl(operation)
        self.port_handler = object()
        self.packet_handler = object()
        self.stats = CommStats()
        self.last_read_ok = True
        self._log_limiter = RateLimitedLogger(interval_s=0.0)

    def check_connected(self):
        return None

    def handle_packet_result(self, comm_result, dxl_error=None, dxl_id=None, context=None):
        if comm_result != COMM_SUCCESS:
            self.stats.record_comm_result(comm_result)
            return False
        return True


def _reader(operation, motor_ids=(0, 1, 2), size=4):
    client = FakeClient(operation)
    return client, DynamixelReader(client, list(motor_ids), 132, size)


def test_successful_read_reports_ok_and_counts_one_attempt() -> None:
    client, reader = _reader(FakeOperation({0: 10, 1: 20, 2: 30}))

    data = reader.read_block()

    assert list(data) == [10, 20, 30]
    assert client.stats.reads == 1
    assert client.stats.read_failures == 0
    assert client.stats.stale_returns == 0
    assert client.last_read_ok is True


def test_failed_read_returns_stale_data_but_counts_it() -> None:
    op = FakeOperation({0: 10, 1: 20, 2: 30})
    client, reader = _reader(op)
    reader.read_block()  # prime the cache

    op.comm_result = COMM_RX_TIMEOUT
    stale = reader.read_block(retries=0)

    # The values are unchanged -- which is exactly why they must be flagged.
    assert list(stale) == [10, 20, 30]
    assert client.last_read_ok is False
    assert client.stats.read_failures == 1
    assert client.stats.stale_returns == 1
    assert client.stats.by_comm_result[COMM_RX_TIMEOUT] == 1
    assert client.stats.read_failure_rate == pytest.approx(0.5)


def test_missing_motor_reply_is_counted_per_motor() -> None:
    op = FakeOperation({0: 1, 1: 2, 2: 3}, available=False)
    client, reader = _reader(op)

    reader.read_block()

    assert client.last_read_ok is False
    assert client.stats.unavailable == {0: 1, 1: 1, 2: 1}


def test_read_fields_counts_failures_and_returns_zeros_when_cache_is_empty() -> None:
    op = FakeOperation({}, comm_result=COMM_RX_TIMEOUT)
    client, reader = _reader(op, size=3)

    (volts, temps) = reader.read_fields(
        (
            (ct.ADDR_PRESENT_INPUT_VOLTAGE, ct.LEN_PRESENT_INPUT_VOLTAGE, 2),
            (ct.ADDR_PRESENT_TEMPERATURE, ct.LEN_PRESENT_TEMPERATURE, 1),
        ),
        retries=0,
    )

    # A cold cache yields zeros, which would read as 0 V / 0 deg C.
    assert np.all(volts == 0) and np.all(temps == 0)
    assert client.stats.read_failures == 1
    assert client.stats.stale_returns == 1
    assert client.last_read_ok is False


def test_stats_snapshot_and_reset() -> None:
    stats = CommStats()
    stats.reads = 10
    stats.read_failures = 2
    stats.record_unavailable(4)

    snap = stats.snapshot()
    assert snap["read_failure_rate"] == pytest.approx(0.2)
    assert snap["unavailable_total"] == 1

    stats.reset()
    assert stats.reads == 0 and stats.unavailable == {}


def test_rate_limited_logger_suppresses_and_reports_count(caplog) -> None:
    limiter = RateLimitedLogger(interval_s=60.0)
    logger = logging.getLogger("test.ratelimit")

    with caplog.at_level(logging.ERROR, logger="test.ratelimit"):
        for _ in range(5):
            limiter.log(logging.ERROR, "k", "boom %s", 1, logger=logger)

    assert len(caplog.records) == 1

    limiter.interval_s = 0.0
    with caplog.at_level(logging.ERROR, logger="test.ratelimit"):
        limiter.log(logging.ERROR, "k", "boom %s", 1, logger=logger)

    assert "4 similar suppressed" in caplog.records[-1].getMessage()
