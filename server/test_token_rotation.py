"""Connection token rotation through the real tenant middleware and both WebSocket routes."""
import json
import os
import re

import anyio
import httpx2
import pytest
from starlette.testclient import TestClient
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

from alldayrec import asr, auth, core, server, setup, tenant
from test_isolation import make
from test_mcp_link_security import live_http

SETUP = "/api/app-setup?rotation=1"
ROTATE = "/api/token/rotate"
YES = {"confirm": True}
AUTH = {"Authorization": "Bearer ta"}


@pytest.fixture
def accounts(tmp_path, monkeypatch):
    a, b = make(tmp_path, "a", "ta"), make(tmp_path, "b", "tb")
    monkeypatch.setattr(core, "TENANTS", [a, b])
    monkeypatch.setattr(tenant, "FILE", tmp_path / "tenants.json")
    rows = [dict(id=t.id, token=t.token, data=str(t.data), recordings=str(t.recordings),
                 extra={"nested": [t.id, "保留"]}) for t in (b, a)]
    setup.private_write(tenant.FILE, json.dumps(rows))
    return a, b


def test_rotate(accounts, monkeypatch):
    a, b = accounts
    path = tenant.FILE
    before = json.loads(path.read_text())
    replace = os.replace
    synced = []
    fsync = os.fsync

    def sync(fd):
        fsync(fd)
        synced.append(os.fstat(fd).st_ino)

    def check(src, dst):
        assert a.token == "ta" and dst == path and src.parent == dst.parent and src != dst
        assert src.stat().st_mode & 0o777 == 0o600 and src.stat().st_ino in synced
        replace(src, dst)

    monkeypatch.setattr(os, "fsync", sync)
    monkeypatch.setattr(os, "replace", check)
    browser = TestClient(server.app)
    old_scope = auth.scope_id(a)
    browser.cookies.set("token", "ta", domain="testserver.local")
    info = browser.get(SETUP)
    assert info.json() == {"token": "ta", "can_rotate_token": True}
    assert info.headers["cache-control"] == "no-store"
    browser.cookies.delete(auth.SCOPE_COOKIE)  # no stale scope cookie may be appended by middleware
    response = browser.post(ROTATE, json={**YES, "id": "b"})
    assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
    fresh = response.json()["token"]
    assert re.fullmatch(r"[\w-]{32}", fresh) and fresh == a.token
    before[1]["token"] = fresh
    assert json.loads(path.read_text()) == before and b.token == "tb"
    assert path.stat().st_mode & 0o777 == 0o600 and tenant.load(path)[1].token == fresh
    cookies = response.headers.get_list("set-cookie")
    assert len(cookies) == 2 and "HttpOnly" in cookies[0] and "HttpOnly" not in cookies[1]
    assert all("SameSite=lax" in c and "Path=/" in c and "Max-Age=31536000" in c for c in cookies)
    assert browser.cookies[auth.SCOPE_COOKIE] == auth.scope_id(a) != old_scope
    assert browser.get(SETUP).json()["token"] == fresh
    client = TestClient(server.app)
    assert client.get(SETUP, headers=AUTH).status_code == 401
    assert client.get(SETUP, headers={"Cookie": "token=ta"}).status_code == 401
    assert client.get(SETUP, headers={"Authorization": "Bearer " + fresh}).status_code == 200
    assert client.get(SETUP, headers={"Authorization": "Bearer tb"}).json()["token"] == "tb"


def test_old_sockets_close(accounts, monkeypatch):
    monkeypatch.setattr(asr, "DRAFT_ENGINE", "fake")
    monkeypatch.setattr(asr, "ASR_VOICE_ENGINE", "fake")

    async def run():
        async with live_http() as c:
            origin = str(c.base_url).rstrip("/").replace("http:", "ws:")
            async with connect(origin + "/ws", additional_headers=AUTH) as page, \
                    connect(origin + "/api/ask/voice/ws", additional_headers=AUTH) as voice, \
                    connect(origin + "/ws", additional_headers={"Cookie": "token=tb"}) as other:
                assert (await c.post(ROTATE, headers=AUTH, json=YES)).status_code == 200
                with anyio.fail_after(3):
                    for socket in (page, voice):
                        with pytest.raises(ConnectionClosed):
                            await socket.recv()
                        assert socket.close_code == 4401
                    await (await other.ping())
                    assert other.close_code is None and len(accounts[1].clients) == 1
                    async with connect(origin + "/ws", additional_headers={"Cookie": "token=" + c.cookies["token"]}) as new:
                        await (await new.ping())
                        assert len(accounts[0].clients) == 1
    anyio.run(run)


def test_requires_login_and_confirmation(accounts):
    client = TestClient(server.app)
    denied = client.post(ROTATE, json=YES)
    assert denied.status_code == 401 and denied.headers["cache-control"] == "no-store"
    for kwargs in ({}, {"json": {}}, {"json": []}, {"json": {"confirm": False}}, {"json": {"confirm": 1}},
                   {"json": {"confirm": "true"}}, {"content": json.dumps(YES)},
                   {"content": "{", "headers": {"Content-Type": "application/json"}}):
        response = client.post(ROTATE, headers={**AUTH, **kwargs.pop("headers", {})}, **kwargs)
        assert response.status_code == 400 and response.headers["cache-control"] == "no-store"
    assert accounts[0].token == "ta"


def test_delayed_confirmation_cannot_rotate_twice(accounts):
    async def run():
        async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=server.app), base_url="http://live.test") as client:
            async def delayed_body():
                yield b'{"confirm":'
                first = await client.post(ROTATE, headers=AUTH, json=YES)
                assert first.status_code == 200
                yield b'true}'

            late = await client.post(ROTATE, headers={**AUTH, "Content-Type": "application/json"}, content=delayed_body())
            assert late.status_code == 401 and "set-cookie" not in late.headers
            assert accounts[0].token == client.cookies["token"]
    anyio.run(run)


@pytest.mark.parametrize("failure", ["file", "directory", "fsync", "replace", "stale", "invalid"])
def test_failed_write(accounts, monkeypatch, failure):
    path = tenant.FILE
    def fail(*args):
        raise OSError

    if failure == "file":
        path.chmod(0o400)
    elif failure == "directory":
        path.parent.chmod(0o500)
    elif failure == "stale":
        path.write_text(path.read_text().replace('"ta"', '"tc"'))
    elif failure == "invalid":
        path.write_text("{")
    else:
        monkeypatch.setattr(os, failure, fail)
    try:
        before = path.read_bytes()
        client = TestClient(server.app, headers=AUTH)
        readonly = failure in ("file", "directory")
        assert client.get(SETUP).json()["can_rotate_token"] is not readonly
        response = client.post(ROTATE, json=YES)
        assert response.status_code == (403 if readonly else 503)
        assert response.headers["cache-control"] == "no-store" and not response.cookies
        assert accounts[0].token == "ta" and path.read_bytes() == before
        assert not list(path.parent.glob(".tenants.json.*.tmp"))
    finally:
        path.parent.chmod(0o700)


def test_external_and_local(accounts, monkeypatch):
    class Provider(auth.BaseAuthProvider):
        async def authenticate(self, conn, scope):
            return auth.AuthResult(accounts[0])

    client = TestClient(server.app)
    with monkeypatch.context() as patch:
        patch.setattr(auth, "_provider", Provider())
        assert "can_rotate_token" not in client.get(SETUP).json()
        assert client.post(ROTATE, json=YES).status_code == 403
    a, _ = accounts
    assert a.token == "ta"
    a.token = ""
    monkeypatch.setattr(core, "TENANTS", [a])
    assert client.get(SETUP).json() == {"token": ""}
    assert client.post(ROTATE, json=YES).status_code == 403
