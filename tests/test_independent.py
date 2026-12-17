import ast
import os
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from nav.core import Decision, Feedback, Observation
from strategies.independent import Strategy


class Detector:
    def generate(self, image, prompt):
        return "[]"


class IndependentTests(unittest.TestCase):
    def test_import_boundary(self):
        tree = ast.parse(Path("strategies/independent.py").read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                self.assertTrue(all(a.name in {"heapq", "json", "math", "os", "re", "numpy"} for a in node.names))
            if isinstance(node, ast.ImportFrom):
                self.assertIn(node.module, {"collections", "itertools"})

    def test_rejected_step(self):
        obs = Observation("navigate to the Cup in the room", None, None, np.full((60,60), 3.0))
        for mode in ["event", "off", "periodic", "dense", "dense_off"]:
            with self.subTest(mode=mode), patch.dict(os.environ, {"REPAIR":mode}):
                agent = Strategy()
                agent.reset()
                agent.act(obs, (), Detector())
                agent.act(obs, (Decision("FORWARD", Feedback("blocked")),), Detector())
                self.assertEqual(agent.pos, 0j)
                self.assertEqual(1 in agent.closed, mode in ("event", "dense"))
                if mode == "periodic":
                    for _ in range(2):
                        agent.act(obs, (), Detector())
                    self.assertIn(1, agent.closed)
                agent.reset()
                self.assertFalse(agent.closed or agent.pending or agent.points)

    def test_detour(self):
        agent = Strategy()
        agent.reset()
        self.assertEqual(agent.route(8)[0], "FORWARD")
        agent.closed.add(1)
        self.assertIn(agent.route(8)[0], ("RIGHT", "LEFT"))
