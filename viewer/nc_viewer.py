"""`nc-viewer`: a 3D view of the room, the visitor's gaze and the targets.

Listens to the engine's OSC output (like nc-monitor) and relays it to a
browser page over Server-Sent Events. Standard library + python-osc only.

    python viewer/nc_viewer.py            # then open http://127.0.0.1:8080

Port 7000 can only be bound by one program. To run alongside TouchDesigner
or nc-monitor, add "127.0.0.1:7003" to osc.destinations and pass --osc-port 7003.

The setup dropdown sends /<prefix>/cmd/setup <name> to the engine's
osc.listen_host:listen_port; the page redraws when the engine's /setup comes back.
"""

from __future__ import annotations

import argparse
import json
import queue
import sys
import threading
import webbrowser
from dataclasses import asdict
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from pythonosc.dispatcher import Dispatcher
from pythonosc.osc_server import BlockingOSCUDPServer
from pythonosc.udp_client import SimpleUDPClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from neurocinema import __version__  # noqa: E402
from neurocinema.config import ConfigError, load_config, room_path  # noqa: E402
from neurocinema.setups import load_setups, startup_name  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from room_geometry import RoomError, load_room

STATIC = Path(__file__).resolve().parent / "static"
MAX_BODY = 4096
CONFIG_FILES = (ROOT / "config/installation.toml", ROOT / "config/local.toml")


class Hub:
    """Fans each OSC message out to every connected browser."""

    def __init__(self, prefix: str):
        self.prefix = prefix.rstrip("/") + "/"
        self.clients: set[queue.Queue] = set()
        self.lock = threading.Lock()
        # Last value per address, so a page opened late starts in the right state.
        self.latest: dict[str, str] = {}

    def handle(self, address: str, *args: object) -> None:
        name = address[len(self.prefix):] if address.startswith(self.prefix) else address
        # Raw EEG (64 Hz x 4) and band powers would crowd out the rest; the page
        # only uses the electrode verdicts.
        if name.startswith("eeg/") and name not in ("eeg/quality", "eeg/status"):
            return
        msg = json.dumps({"a": name, "v": list(args)})
        with self.lock:
            if name != "event":
                self.latest[name] = msg
            for q in self.clients:
                if q.qsize() < 200:  # a stalled tab must not grow memory
                    q.put(msg)

    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue()
        with self.lock:
            for msg in self.latest.values():
                q.put(msg)
            self.clients.add(q)
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self.lock:
            self.clients.discard(q)


def make_handler(hub: Hub, config_paths: list[Path], room_path: Path):
    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=str(STATIC), **kw)

        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path == "/config.json":
                # Re-read on every page load, so a reload picks up edited angles.
                try:
                    full = load_config(config_paths)
                    targets = full.targets
                    setups = load_setups(targets)
                    body = json.dumps({"targets": asdict(targets), "bounds": list(targets.bounds()),
                                       "room": load_room(room_path),
                                       "room_name": room_path.stem,  # "onx", "mit-museum"
                                       "setups": {n: s.as_json() for n, s in setups.items()},
                                       "active": startup_name(targets, setups),
                                       # For the backends card and the status page links.
                                       "source": full.source.kind,
                                       "imu_backend": full.imu.backend,
                                       "status_page": {"enabled": full.status_page.enabled,
                                                       "port": full.status_page.port},
                                       # This checkout's version; the engine's own comes
                                       # with /nc/event engine_started.
                                       "version": __version__})
                except (ConfigError, RoomError, OSError) as e:
                    self.send_error(500, str(e))
                    return
                self._send(body.encode(), "application/json")
            elif self.path == "/events":
                self._stream()
            else:
                super().do_GET()

        def do_POST(self):
            # JSON only: a cross-site form cannot send it without a CORS preflight,
            # which this server does not answer.
            length = int(self.headers.get("Content-Length") or 0)
            if self.path != "/api/setup":
                self.send_error(404)
                return
            if length > MAX_BODY or self.headers.get_content_type() != "application/json":
                self.send_error(400, "expected a small JSON body")
                return
            try:
                name = json.loads(self.rfile.read(length) or b"{}").get("name")
            except (ValueError, AttributeError):
                name = None
            if not isinstance(name, str):
                self.send_error(400, 'expected {"name": "<setup>"}')
                return
            try:
                osc = load_config(config_paths).osc
            except (ConfigError, OSError) as e:
                self.send_error(500, str(e))
                return
            # The engine checks the name (unknown: a warning, nothing changes).
            SimpleUDPClient(osc.listen_host, osc.listen_port).send_message(f"{osc.prefix}/cmd/setup", name)
            self._send(b'{"ok": true}', "application/json")

        def _send(self, body: bytes, ctype: str):
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _stream(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            q = hub.subscribe()
            try:
                while True:
                    try:
                        msg = q.get(timeout=5)
                        self.wfile.write(f"data: {msg}\n\n".encode())
                    except queue.Empty:
                        self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                hub.unsubscribe(q)

    return Handler


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="nc-viewer", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--osc-host", default="127.0.0.1")
    p.add_argument("--osc-port", type=int, default=7000, help="port the engine sends to (default 7000)")
    p.add_argument("--prefix", default="/nc")
    p.add_argument("--http-port", type=int, default=8080, help="port of the web page (default 8080)")
    p.add_argument("-c", "--config", type=Path, action="append",
                   help="TOML config file (repeatable; default config/installation.toml then config/local.toml)")
    p.add_argument("--room", type=Path, default=None,
                   help="room/screen geometry TOML (default: the room the config picks, "
                        "[targets] room -> config/rooms/<room>.toml, as the engine)")
    p.add_argument("--no-browser", action="store_true", help="do not open the page automatically")
    args = p.parse_args(argv)

    config_paths = args.config or [c for c in CONFIG_FILES if c.exists()]
    try:
        cfg = load_config(config_paths)
        load_setups(cfg.targets)
        room_file = args.room or room_path(cfg.targets)
        load_room(room_file)
    except (ConfigError, RoomError) as e:
        print(f"config error: {e}", file=sys.stderr)
        return 1

    hub = Hub(args.prefix)
    dispatcher = Dispatcher()
    dispatcher.set_default_handler(hub.handle)
    try:
        # One thread for every packet: hub.handle is quick, and a thread per packet
        # costs several % CPU at the engine's message rate.
        osc = BlockingOSCUDPServer((args.osc_host, args.osc_port), dispatcher)
    except OSError as e:
        print(f"cannot listen for OSC on {args.osc_host}:{args.osc_port}: {e}\n"
              "If TouchDesigner or nc-monitor already uses this port, add another destination "
              "in the config (osc.destinations) and pass --osc-port.", file=sys.stderr)
        return 1
    threading.Thread(target=osc.serve_forever, daemon=True).start()

    http = ThreadingHTTPServer(("127.0.0.1", args.http_port), make_handler(hub, config_paths, room_file))
    http.daemon_threads = True
    url = f"http://127.0.0.1:{args.http_port}"
    print(f"nc-viewer v{__version__}: OSC in on {args.osc_host}:{args.osc_port}, viewer at {url} (Ctrl-C to stop)")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        http.serve_forever()
    except KeyboardInterrupt:
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
