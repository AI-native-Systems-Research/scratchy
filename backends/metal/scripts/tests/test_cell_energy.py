# SPDX-License-Identifier: Apache-2.0
# Copyright contributors to the vLLM project

"""Tests for backends/metal/scripts/cell_energy.py. Standard library only.

    python3 -m unittest discover -s scripts/tests
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cell_energy  # noqa: E402


def rows(*joules, start=100.0):
    """One-second power rows from `start`: (unix_s, interval_s, cpu, gpu, ane), each `joules`
    a (cpu, gpu, ane) for the second that ended at unix_s."""
    return [[start + i + 1, 1.0, *j] for i, j in enumerate(joules)]


class PerRequest(unittest.TestCase):
    def cell(self, starts, e2els_ms):
        return {"started_unix_s": 100.0, "ended_unix_s": 104.0,
                "start_times": starts, "e2els_ms": e2els_ms}

    def test_a_lone_request_takes_every_joule_it_ran_over(self):
        log = rows((1, 1, 0), (2, 2, 0), (3, 3, 0), (4, 4, 0))
        j = cell_energy.per_request(self.cell([0.0, 2.0], [2000.0, 2000.0]), log)
        self.assertEqual(j, [6.0, 14.0])

    def test_requests_in_flight_together_share_a_second_by_their_time_in_it(self):
        # One request over all 4 s; another over the second half: the last two seconds are
        # shared, each request half of them.
        log = rows((2, 0, 0), (2, 0, 0), (2, 0, 0), (2, 0, 0))
        j = cell_energy.per_request(self.cell([0.0, 2.0], [4000.0, 2000.0]), log)
        self.assertEqual(j, [6.0, 2.0])
        self.assertAlmostEqual(sum(j), 8.0, msg="the cell's joules, all of them")

    def test_a_failed_request_has_none(self):
        log = rows((1, 0, 0), (1, 0, 0), (1, 0, 0), (1, 0, 0))
        j = cell_energy.per_request(self.cell([0.0, 1.0], [4000.0, None]), log)
        self.assertEqual(j, [4.0, None])

    def test_a_cell_without_request_times_or_log_has_none(self):
        no_times = {"started_unix_s": 100.0, "ended_unix_s": 104.0}
        self.assertIsNone(cell_energy.per_request(no_times, rows((1, 0, 0))))
        self.assertIsNone(cell_energy.per_request(self.cell([0.0], [1000.0]), rows((1, 0, 0), start=500.0)))


class PerPhase(unittest.TestCase):
    def cell(self, starts, ttfts_ms, e2els_ms):
        return {"started_unix_s": 100.0, "ended_unix_s": 104.0, "start_times": starts,
                "ttfts_ms": ttfts_ms, "e2els_ms": e2els_ms}

    def test_one_request_at_a_time_splits_at_the_first_token(self):
        # Request 1: prefill second 1 (2 J), decode second 2 (4 J). Request 2: prefill the first
        # half of second 3 (3 of 6 J), decode the rest of it and second 4 (3 + 8 J).
        log = rows((1, 1, 0), (2, 2, 0), (3, 3, 0), (4, 4, 0))
        cell = self.cell([0.0, 2.0], [1000.0, 500.0], [2000.0, 2000.0])
        prefill, decode = cell_energy.per_phase(cell, log)
        self.assertEqual(prefill, [2.0, 3.0])
        self.assertEqual(decode, [4.0, 11.0])
        whole = cell_energy.per_request(cell, log)
        self.assertEqual([p + d for p, d in zip(prefill, decode)], whole, "the request's joules")

    def test_requests_in_flight_together_have_no_split(self):
        # A step of two requests holds one's prompt tokens beside the other's decode tokens: no
        # counter splits it, so no phase figure, rather than a share by time.
        log = rows((2, 0, 0), (2, 0, 0), (2, 0, 0), (2, 0, 0))
        cell = self.cell([0.0, 2.0], [500.0, 500.0], [4000.0, 2000.0])
        self.assertIsNone(cell_energy.per_phase(cell, log))

    def test_a_failed_request_has_no_phases(self):
        log = rows((1, 0, 0), (1, 0, 0), (1, 0, 0), (1, 0, 0))
        cell = self.cell([0.0, 2.0], [1000.0, None], [2000.0, None])
        prefill, decode = cell_energy.per_phase(cell, log)
        self.assertEqual((prefill, decode), ([1.0, None], [1.0, None]))

    def test_a_cell_file_gets_its_phases(self):
        import json
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            path, log = Path(d, "cell.json"), Path(d, "power.csv")
            path.write_text(json.dumps({**self.cell([0.0], [1000.0], [2000.0]), "completed": 1,
                                        "total_output_tokens": 10}))
            log.write_text("".join(f"{100 + i + 1},1.0,1,1,0\n" for i in range(4)))
            cell_energy.fold(str(path), str(log))
            cell = json.loads(path.read_text())
            self.assertEqual(cell["task_prefill_joules"], [2.0])
            self.assertEqual(cell["task_decode_joules"], [2.0])


class Window(unittest.TestCase):
    def test_a_window_takes_the_seconds_inside_it_whole(self):
        log = rows((1, 2, 0), (3, 4, 0), (5, 6, 1), (7, 8, 0))
        e = cell_energy.window(log, 101.0, 103.0)
        self.assertEqual((e["cpu_j"], e["gpu_j"], e["ane_j"]), (8.0, 10.0, 1.0))
        self.assertEqual(e["soc_j"], 19.0)
        self.assertEqual(e["window_s"], 2.0)
        self.assertEqual(e["samples"], 2)

    def test_a_window_takes_a_part_second_by_its_share(self):
        # 100.5 to 102.25: half of the first second, all of the second, a quarter of the third.
        log = rows((2, 0, 0), (4, 0, 0), (8, 0, 0))
        e = cell_energy.window(log, 100.5, 102.25)
        self.assertAlmostEqual(e["cpu_j"], 1 + 4 + 2)
        self.assertAlmostEqual(e["window_s"], 1.75)

    def test_a_window_the_log_does_not_cover_is_none(self):
        log = rows((1, 1, 1), (1, 1, 1))
        self.assertIsNone(cell_energy.window(log, 50.0, 60.0))
        # Partly covered: the log missing a stretch of it is no reading.
        self.assertIsNone(cell_energy.window(log, 101.0, 110.0))


    def test_a_long_window_keeps_its_energy_over_a_gap_of_seconds(self):
        # Two hours of one-joule seconds with 5 s missing: past the fixed slack, under a share of
        # the window. The missed seconds count at the window's own mean power, and are recorded.
        log = rows(*[(1, 0, 0)] * 7200)
        del log[3600:3605]
        e = cell_energy.window(log, 100.0, 7300.0)
        self.assertIsNotNone(e)
        self.assertEqual(e["uncovered_s"], 5.0)
        self.assertAlmostEqual(e["cpu_j"], 7200.0, places=1)
        self.assertEqual(e["window_s"], 7200.0)

    def test_a_quarter_hour_window_keeps_its_energy_over_the_samplers_own_misses(self):
        # The sampler misses about 0.2% of a window, spread across it: 927 s with 2 s missing
        # (a base M5's oMLX MuSiQue cell, 2026-12-01) is past the fixed slack, under the share.
        log = rows(*[(1, 0, 0)] * 927)
        del log[300], log[600]
        e = cell_energy.window(log, 100.0, 1027.0)
        self.assertIsNotNone(e)
        self.assertEqual(e["uncovered_s"], 2.0)

    def test_a_short_window_still_needs_the_fixed_slack(self):
        # 3 s missing from a 10 s window: the share would allow 0.05 s, the fixed slack 1.5 s.
        log = rows(*[(1, 0, 0)] * 10)
        del log[4:7]
        self.assertIsNone(cell_energy.window(log, 100.0, 110.0))

    def test_a_window_missing_more_than_its_share_is_none(self):
        log = rows(*[(1, 0, 0)] * 7200)
        del log[3600:3700]
        self.assertIsNone(cell_energy.window(log, 100.0, 7300.0))

    def test_a_covered_window_misses_nothing(self):
        e = cell_energy.window(rows((1, 1, 1), (1, 1, 1)), 100.0, 102.0)
        self.assertEqual(e["uncovered_s"], 0.0)


class Per(unittest.TestCase):
    def test_a_cells_energy_per_request_token_and_right_answer(self):
        cell = {"completed": 10, "failed": 0, "total_output_tokens": 500, "num_tasks": 10,
                "accuracy": 0.5}
        e = cell_energy.per(cell, {"soc_j": 200.0, "window_s": 20.0})
        self.assertEqual(e["j_per_request"], 20.0)
        self.assertEqual(e["j_per_output_token"], 0.4)
        self.assertEqual(e["soc_avg_w"], 10.0)
        # 200 J over 5 right answers.
        self.assertEqual(e["j_per_right_answer"], 40.0)

    def test_a_failed_request_still_costs_its_share(self):
        # Every request sent spent energy, answered or not.
        cell = {"completed": 3, "failed": 1, "total_output_tokens": 30}
        e = cell_energy.per(cell, {"soc_j": 40.0, "window_s": 4.0})
        self.assertEqual(e["j_per_request"], 10.0)
        self.assertNotIn("j_per_right_answer", e, "nothing scored")

    def test_no_right_answer_is_no_figure_not_infinity(self):
        cell = {"completed": 4, "total_output_tokens": 40, "num_tasks": 4, "accuracy": 0.0}
        e = cell_energy.per(cell, {"soc_j": 40.0, "window_s": 4.0})
        self.assertIsNone(e["j_per_right_answer"])


class Fold(unittest.TestCase):
    def test_a_cell_file_gets_its_energy(self):
        import json
        import tempfile

        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "power.csv"
            log.write_text("".join(f"{r[0]},{r[1]},{r[2]},{r[3]},{r[4]}\n"
                                   for r in rows((1, 1, 0), (1, 1, 0), (1, 1, 0))))
            cell = Path(d) / "cell.json"
            cell.write_text(json.dumps({"started_unix_s": 100.0, "ended_unix_s": 102.0,
                                        "completed": 2, "total_output_tokens": 8}))
            cell_energy.fold(str(cell), str(log))
            e = json.loads(cell.read_text())["energy"]
            self.assertEqual(e["soc_j"], 4.0)
            self.assertEqual(e["j_per_request"], 2.0)
            # A cell with no window (an older bench serve's) is left as it is.
            cell.write_text(json.dumps({"completed": 2}))
            cell_energy.fold(str(cell), str(log))
            self.assertNotIn("energy", json.loads(cell.read_text()))


if __name__ == "__main__":
    unittest.main()
