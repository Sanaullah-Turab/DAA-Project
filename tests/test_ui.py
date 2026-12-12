"""Integration tests for the local demonstration web UI server and JSON API."""

from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from ambulance_routing.ui import DemoSessionState, create_ui_handler


class TestDemoWebUI(unittest.TestCase):
    def setUp(self) -> None:
        results_dir = Path(__file__).resolve().parent.parent / "results"
        self.session = DemoSessionState(results_dir=results_dir)
        handler = create_ui_handler(self.session)
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.port = self.server.server_port
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def _get(self, path: str) -> tuple[int, bytes]:
        with urlopen(f"http://127.0.0.1:{self.port}{path}") as resp:
            return resp.status, resp.read()

    def _post(self, path: str, payload: dict) -> tuple[int, dict]:
        req = Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))

    def test_html_state_dispatch_update_and_reset(self) -> None:
        status, html = self._get("/")
        self.assertEqual(status, 200)
        self.assertIn(b"Emergency Ambulance Route Optimizer", html)

        status, state_raw = self._get("/api/state")
        self.assertEqual(status, 200)
        state = json.loads(state_raw.decode("utf-8"))
        self.assertEqual(state["scenario"], "lahore")
        self.assertEqual(state["num_vertices"], 12)

        status, disp = self._post("/api/dispatch", {"incident": 5})
        self.assertEqual(status, 200)
        self.assertTrue(disp["dijkstra"]["feasible"])
        self.assertEqual(disp["dijkstra"]["total_travel_minutes"], 14.0)
        self.assertEqual(disp["floyd"]["total_travel_minutes"], 14.0)

        self._post("/api/update", {"kind": "congestion", "u": 0, "v": 8, "new_weight": 20.0})
        self._post("/api/update", {"kind": "closure", "u": 5, "v": 10})
        _, disp_after = self._post("/api/dispatch", {"incident": 5})
        self.assertEqual(disp_after["dijkstra"]["total_travel_minutes"], 22.0)
        self.assertEqual(disp_after["dijkstra"]["station"], 2)
        self.assertEqual(disp_after["dijkstra"]["hospital"], 4)

        _, reset_state = self._post("/api/reset", {"scenario": "unreachable"})
        self.assertEqual(reset_state["scenario"], "unreachable")
        _, unreach = self._post("/api/dispatch", {"incident": reset_state["incidents"][-1]})
        self.assertFalse(unreach["dijkstra"]["feasible"])
        self.assertEqual(unreach["dijkstra"]["status"], "unreachable_incident")

    def test_benchmarks_endpoint_and_error_handling(self) -> None:
        status, raw = self._get("/api/benchmarks")
        self.assertEqual(status, 200)
        payload = json.loads(raw.decode("utf-8"))
        self.assertEqual(len(payload["proxies"]), 8)

        with self.assertRaises(HTTPError) as ctx:
            self._post("/api/reset", {"scenario": "nonexistent"})
        self.assertEqual(ctx.exception.code, 400)

    def test_dispatch_settle_order_payload(self) -> None:
        _, html = self._get("/")
        self.assertIn(b"How Dijkstra Settled Nodes", html)
        self.assertIn(
            b"INF means no directed road path exists from the row node to the column node.",
            html,
        )

        _, disp = self._post("/api/dispatch", {"incident": 5})
        settle = disp["settle_order"]
        from_stn = settle["from_station"]
        from_inc = settle["from_incident"]

        self.assertGreater(len(from_stn), 0)
        self.assertEqual(from_stn[0]["node_id"], disp["dijkstra"]["station"])
        self.assertEqual(from_stn[0]["time_min"], 0.0)
        self.assertEqual(from_stn[0]["reached_from"], "Source")
        stn_times = [row["time_min"] for row in from_stn]
        self.assertEqual(stn_times, sorted(stn_times))

        self.assertGreater(len(from_inc), 0)
        self.assertEqual(from_inc[0]["node_id"], 5)
        self.assertEqual(from_inc[0]["time_min"], 0.0)
        self.assertEqual(from_inc[0]["reached_from"], "Source")
        inc_times = [row["time_min"] for row in from_inc]
        self.assertEqual(inc_times, sorted(inc_times))


if __name__ == "__main__":
    unittest.main()
