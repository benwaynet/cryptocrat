"""Tests for the Hyperliquid data adapter."""
import json
from unittest.mock import MagicMock

import httpx
import pytest

from cryptocrat.data.hyperliquid import HyperliquidClient


class FakeResponse:
    def __init__(self, status_code: int, json_data: dict):
        self.status_code = status_code
        self._json = json_data

    def json(self):
        return self._json

    def raise_for_status(self):
        if self.status_code >= 400:
            raise httpx.HTTPStatusError(
                f"{self.status_code}",
                request=MagicMock(),
                response=MagicMock(status_code=self.status_code),
            )


class TestHyperliquidClient:
    def test_ping_true_when_meta_ok(self, monkeypatch):
        client = HyperliquidClient()
        calls = []

        def fake_post(url, json=None):
            calls.append(json)
            return FakeResponse(200, {"universe": [{"name": "BTC"}]})

        monkeypatch.setattr(client._client, "post", fake_post)
        assert client.ping() is True
        assert calls == [{"type": "meta"}]

    def test_ping_false_when_request_fails(self, monkeypatch):
        client = HyperliquidClient()

        def fake_post(url, json=None):
            raise httpx.RequestError("network error", request=MagicMock())

        monkeypatch.setattr(client._client, "post", fake_post)
        assert client.ping() is False

    def test_retry_on_transient_503(self, monkeypatch):
        client = HyperliquidClient(backoff_seconds=0.0)
        responses = [
            FakeResponse(503, {}),
            FakeResponse(200, {"universe": []}),
        ]
        idx = 0

        def fake_post(url, json=None):
            nonlocal idx
            resp = responses[idx]
            idx += 1
            return resp

        monkeypatch.setattr(client._client, "post", fake_post)
        result = client.get_meta()
        assert result == {"universe": []}
        assert idx == 2

    def test_raises_on_permanent_error(self, monkeypatch):
        client = HyperliquidClient(backoff_seconds=0.0)

        def fake_post(url, json=None):
            return FakeResponse(400, {"error": "bad request"})

        monkeypatch.setattr(client._client, "post", fake_post)
        with pytest.raises(httpx.HTTPStatusError):
            client.get_meta()

    def test_get_all_mids(self, monkeypatch):
        client = HyperliquidClient()

        def fake_post(url, json=None):
            return FakeResponse(200, {"BTC": "64200.5", "ETH": "3450.0"})

        monkeypatch.setattr(client._client, "post", fake_post)
        mids = client.get_all_mids()
        assert mids == {"BTC": "64200.5", "ETH": "3450.0"}
