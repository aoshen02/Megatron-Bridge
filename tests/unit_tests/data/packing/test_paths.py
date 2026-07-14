# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for NFS-aware packed-Parquet path resolution."""

from pathlib import Path

import pytest

from megatron.bridge.data.packing import paths as paths_mod
from megatron.bridge.data.packing.paths import (
    _refresh_directory_metadata,
    resolve_packed_parquet_paths_with_retry,
)


pytestmark = pytest.mark.unit


def test_retry_resolves_immediately_without_refresh_or_sleep(monkeypatch):
    expected = ["/data/shard.idx.parquet"]
    refreshes = []
    sleeps = []
    monkeypatch.setattr(paths_mod, "_resolve_parquet_paths", lambda _spec: expected)
    monkeypatch.setattr(paths_mod, "_refresh_directory_metadata", refreshes.append)
    monkeypatch.setattr(paths_mod.time, "sleep", sleeps.append)

    assert resolve_packed_parquet_paths_with_retry("/data/shard.idx.parquet") == expected
    assert refreshes == []
    assert sleeps == []


def test_retry_refreshes_and_backs_off_until_visible(monkeypatch):
    attempts = []
    refreshes = []
    sleeps = []

    def _resolve(spec):
        attempts.append(spec)
        if len(attempts) < 3:
            raise ValueError("not visible yet")
        return [spec]

    monkeypatch.setattr(paths_mod, "_resolve_parquet_paths", _resolve)
    monkeypatch.setattr(paths_mod, "_refresh_directory_metadata", refreshes.append)
    monkeypatch.setattr(paths_mod.time, "sleep", sleeps.append)

    spec = "/data/shard.idx.parquet"
    assert resolve_packed_parquet_paths_with_retry(spec, max_attempts=5, backoff_s=1.0) == [spec]
    assert attempts == [spec, spec, spec]
    assert refreshes == [spec, spec]
    assert sleeps == [1.0, 2.0]


def test_retry_reraises_last_resolution_error_after_exhaustion(monkeypatch):
    errors = [ValueError(f"attempt {attempt}") for attempt in range(1, 4)]
    refreshes = []
    sleeps = []

    def _resolve(_spec):
        raise errors.pop(0)

    monkeypatch.setattr(paths_mod, "_resolve_parquet_paths", _resolve)
    monkeypatch.setattr(paths_mod, "_refresh_directory_metadata", refreshes.append)
    monkeypatch.setattr(paths_mod.time, "sleep", sleeps.append)

    with pytest.raises(ValueError, match="attempt 3"):
        resolve_packed_parquet_paths_with_retry("/data/missing.idx.parquet", max_attempts=3, backoff_s=0.5)

    assert errors == []
    assert len(refreshes) == 2
    assert sleeps == [0.5, 1.0]


def test_retry_raises_when_resolver_repeatedly_returns_empty(monkeypatch):
    attempts = []
    refreshes = []
    sleeps = []

    def _resolve(spec):
        attempts.append(spec)
        return []

    monkeypatch.setattr(paths_mod, "_resolve_parquet_paths", _resolve)
    monkeypatch.setattr(paths_mod, "_refresh_directory_metadata", refreshes.append)
    monkeypatch.setattr(paths_mod.time, "sleep", sleeps.append)

    with pytest.raises(ValueError, match="No Parquet files found for spec after 3 attempts"):
        resolve_packed_parquet_paths_with_retry("/data/packed", max_attempts=3, backoff_s=0.25)

    assert len(attempts) == 3
    assert len(refreshes) == 2
    assert sleeps == [0.25, 0.5]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"max_attempts": 0}, "max_attempts must be at least 1"),
        ({"max_attempts": -1}, "max_attempts must be at least 1"),
        ({"backoff_s": -0.1}, "backoff_s must be finite and non-negative"),
        ({"backoff_s": float("nan")}, "backoff_s must be finite and non-negative"),
        ({"backoff_s": float("inf")}, "backoff_s must be finite and non-negative"),
    ],
)
def test_retry_rejects_invalid_parameters_before_resolution(monkeypatch, kwargs, message):
    def _unexpected_resolve(_spec):
        raise AssertionError("resolution must not run for invalid retry parameters")

    monkeypatch.setattr(paths_mod, "_resolve_parquet_paths", _unexpected_resolve)

    with pytest.raises(ValueError, match=message):
        resolve_packed_parquet_paths_with_retry("/data/shard.idx.parquet", **kwargs)


def test_retry_keeps_uri_backends_one_shot(monkeypatch):
    attempts = []

    def _resolve(spec):
        attempts.append(spec)
        raise ValueError("MSC backend does not support glob operations")

    monkeypatch.setattr(paths_mod, "_resolve_parquet_paths", _resolve)
    monkeypatch.setattr(
        paths_mod,
        "_refresh_directory_metadata",
        lambda _spec: pytest.fail("local metadata refresh must not run for a URI"),
    )
    monkeypatch.setattr(paths_mod.time, "sleep", lambda _delay: pytest.fail("URI resolution must not back off"))

    with pytest.raises(ValueError, match="MSC backend"):
        resolve_packed_parquet_paths_with_retry("s3://bucket/shard_*.parquet")

    assert attempts == ["s3://bucket/shard_*.parquet"]


def test_retry_raises_when_uri_backend_returns_empty(monkeypatch):
    monkeypatch.setattr(paths_mod, "_resolve_parquet_paths", lambda _spec: [])
    monkeypatch.setattr(
        paths_mod,
        "_refresh_directory_metadata",
        lambda _spec: pytest.fail("local metadata refresh must not run for a URI"),
    )
    monkeypatch.setattr(paths_mod.time, "sleep", lambda _delay: pytest.fail("URI resolution must not back off"))

    with pytest.raises(ValueError, match="No Parquet files found for URI spec"):
        resolve_packed_parquet_paths_with_retry("s3://bucket/shard_*.parquet")


def test_refresh_walks_to_nearest_existing_ancestor(monkeypatch, tmp_path):
    spec = str(tmp_path / "missing" / "nested" / "shard_*.parquet")
    visited = []

    def _listdir(directory):
        directory = Path(directory)
        visited.append(directory)
        if directory != tmp_path:
            raise FileNotFoundError(directory)
        return []

    monkeypatch.setattr(paths_mod.os, "listdir", _listdir)

    _refresh_directory_metadata(spec)

    assert visited == [tmp_path / "missing" / "nested", tmp_path / "missing", tmp_path]


def test_refresh_does_not_touch_local_filesystem_for_uri(monkeypatch):
    monkeypatch.setattr(paths_mod.os, "listdir", lambda _path: pytest.fail("must not list a URI locally"))

    _refresh_directory_metadata("s3://bucket/shard_*.parquet")
