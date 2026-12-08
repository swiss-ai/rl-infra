"""HANGANG single-node NCCL override scope."""

import unittest

from kisti_nccl import configure_single_node_nccl


class SingleNodeNCCLTests(unittest.TestCase):
    def test_single_node_apertus_replaces_inherited_image_network(self):
        inherited = {"NCCL_NET": "AWS Libfabric", "NCCL_NET_PLUGIN": "aws"}
        inherited.update(configure_single_node_nccl({
            "site": "hangang", "model": "apertus8b", "nodes": 1, "mode": "debug",
        }))
        self.assertEqual(inherited["NCCL_NET"], "Socket")
        self.assertEqual(inherited["NCCL_NET_PLUGIN"], "none")

    def test_only_exact_single_node_debug_plan_is_overridden(self):
        cases = (
            {"site": "alps", "model": "apertus8b", "nodes": 1, "mode": "debug"},
            {"site": "hangang", "model": "apertus8b", "nodes": 2, "mode": "debug"},
            {"site": "hangang", "model": "chonk", "nodes": 1, "mode": "debug"},
            {"site": "hangang", "model": "apertus8b", "nodes": True, "mode": "debug"},
            {"site": "hangang", "model": "apertus8b", "nodes": "1", "mode": "debug"},
        )
        for plan in cases:
            with self.subTest(plan=plan):
                self.assertEqual(configure_single_node_nccl(plan), {})

    def test_mode_does_not_change_single_node_scope(self):
        self.assertEqual(
            configure_single_node_nccl({
                "site": "hangang", "model": "apertus8b", "nodes": 1, "mode": "full",
            }),
            {"NCCL_NET": "Socket", "NCCL_NET_PLUGIN": "none"},
        )


if __name__ == "__main__":
    unittest.main()
