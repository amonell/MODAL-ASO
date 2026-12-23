"""Loopback-only Space server. Receives short-lived local tokens over a pipe."""
from contextlib import contextmanager
import json
from pathlib import Path
import secrets
import socket
import subprocess
import sys
from threading import Thread


@contextmanager
def browser(port, demo, log):
    token = secrets.token_hex(32)
    access = "" if demo else secrets.token_hex(32)
    with socket.socket() as listener:
        with log.stage("local_port"):
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind(("127.0.0.1", port))
            listener.listen()
        host = f"http://127.0.0.1:{listener.getsockname()[1]}"
        # Bind before launch. A competing process cannot receive the worker secret.
        with subprocess.Popen([sys.executable, "-B", __file__, str(listener.fileno())],
                              env={}, start_new_session=True, pass_fds=(listener.fileno(),), stdin=subprocess.PIPE,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as server:
            listener.close()
            try:
                config = dict(token=token, access=access, host=host, path=str(log.path), session=log.session)
                server.stdin.write((json.dumps(config) + "\n").encode())
                server.stdin.flush()
                print("Open this link on this machine. Press Ctrl+C here to stop.", flush=True)
                # A reused loopback port can still have the previous release's
                # HTML cached. Keep the access token exclusively in the fragment.
                print(host + "/?ui=3" + ("#pilot=" + access if access else ""), flush=True)
                yield host, {"X-Worker-Token": token}
            finally:
                server.stdin.close()
                try:
                    server.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()
                log.record("browser_stopped", returncode=server.returncode)


def local_app(config, log):
    from starlette.datastructures import Headers
    from starlette.responses import Response
    if __package__:
        from ..space.server import create_app
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "space"))
        from server import create_app

    def observe(action, run, status):
        log.request(run).record("browser_" + action, status=status)

    access = config["access"]
    app = create_app(config["token"], demo=not access, observe=observe)

    async def local(scope, receive, send):
        headers = Headers(scope=scope)
        path = scope["path"]
        action = path.removeprefix("/api/")
        if action not in ("worker", "submit", "upload", "availability", "status", "answer", "decide", "cancel"):
            action = "other"

        async def respond(message):
            if message["type"] == "http.response.start" and message["status"] >= 400 and path.startswith("/api/"):
                log.record("http_error", action=action, http=message["status"])
            await send(message)

        if ("http://" + headers.get("host", "") != config["host"]
                or headers.get("origin", config["host"]) != config["host"]
                or (access and path.startswith("/api/") and path != "/api/worker"
                    and not secrets.compare_digest(headers.get("x-local-access", "").encode(), access.encode()))):
            return await Response(status_code=403)(scope, receive, respond)
        with log.stage("web_request", quiet=True):
            await app(scope, receive, respond)

    return local


def serve():
    from journal import Journal
    config = json.loads(sys.stdin.readline())
    log = Journal(Path(config["path"]), config["session"])
    with log.stage("local_web"):
        import uvicorn
        local = local_app(config, log)
        settings = uvicorn.Config(local, access_log=False, proxy_headers=False, lifespan="off",
                                  ws="none", log_config=None, timeout_graceful_shutdown=1)
        server = uvicorn.Server(settings)

        def stop_on_parent_exit():
            sys.stdin.read()
            server.should_exit = True

        # The server cannot outlive a killed or disconnected terminal worker.
        Thread(target=stop_on_parent_exit, daemon=True).start()
        with socket.socket(fileno=int(sys.argv[1])) as listener:
            server.run(sockets=[listener])


if __name__ == "__main__":
    serve()
