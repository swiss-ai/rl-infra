import unittest
from unittest.mock import patch

import cluster_limits


class ClusterLimitsTest(unittest.TestCase):
    @patch("cluster_limits._run")
    def test_explicit_highprio2_uses_user_qos_permissions(self, run):
        run.side_effect = [
            "PartitionName=highprio AllowAccounts=infra01 AllowQos=highprio,highprio2 MaxNodes=UNLIMITED MaxTime=3-00:00:00 QoS=N/A",
            f"infra01||normal|\ninfra01|{cluster_limits.getpass.getuser()}|highprio2,normal|\n",
            "highprio2|UNLIMITED|\n",
        ]
        result = cluster_limits.query_limits("highprio", 12, qos="highprio2")
        self.assertEqual(result["job_seconds"], 3 * 86400)
        self.assertIn("jobQoS=highprio2", result["source"])
        self.assertIn("name=highprio2", run.call_args.args)

    @patch("cluster_limits._run")
    def test_highprio2_is_rejected_on_normal_partition(self, run):
        run.side_effect = [
            "PartitionName=normal AllowAccounts=ALL AllowQos=normal MaxNodes=UNLIMITED MaxTime=12:00:00 QoS=N/A",
            f"infra01||normal|\ninfra01|{cluster_limits.getpass.getuser()}|highprio2,normal|\n",
        ]
        with self.assertRaisesRegex(RuntimeError, "allowed QoS"):
            cluster_limits.query_limits("normal", 1, qos="highprio2")

    @patch("cluster_limits.subprocess.run")
    def test_failed_slurm_query_includes_stderr(self, run):
        run.side_effect = cluster_limits.subprocess.CalledProcessError(
            1, ["scontrol", "show", "partition", "intTest", "-o"],
            stderr="DNS SRV lookup failed",
        )
        with self.assertRaisesRegex(RuntimeError, "DNS SRV lookup failed"):
            cluster_limits._run("scontrol", "show", "partition", "intTest", "-o")

    @patch("cluster_limits.time.sleep")
    @patch("cluster_limits.subprocess.run")
    def test_transient_dns_failure_retries_query(self, run, sleep):
        run.side_effect = [
            cluster_limits.subprocess.CalledProcessError(
                1, ["scontrol"], stderr="resolve_ctls_from_dns_srv: Unknown host",
            ),
            cluster_limits.subprocess.CompletedProcess(["scontrol"], 0, "partition data", ""),
        ]
        self.assertEqual(cluster_limits._run("scontrol"), "partition data")
        self.assertEqual(run.call_count, 2)
        sleep.assert_called_once_with(cluster_limits.DNS_RETRY_DELAY)

    def test_slurm_time_formats(self):
        self.assertEqual(cluster_limits._seconds("01:30:00"), 5400)
        self.assertEqual(cluster_limits._seconds("1-00:00:00"), 86400)
        self.assertIsNone(cluster_limits._seconds("UNLIMITED"))
        with self.assertRaisesRegex(ValueError, "invalid Slurm time limit"):
            cluster_limits._seconds("12:60:00")

    @patch("cluster_limits._run")
    def test_live_result_uses_smaller_partition_and_qos_walltime(self, run):
        run.side_effect = [
            "PartitionName=normal AllowAccounts=infra01 AllowQos=normal MaxNodes=UNLIMITED MaxTime=12:00:00 QoS=(null)",
            f"infra01||normal|normal\ninfra01|{cluster_limits.getpass.getuser()}|normal|normal\n",
            "normal|1-00:00:00|\n",
        ]
        result = cluster_limits.query_limits("normal", 12)
        self.assertEqual(result["job_seconds"], 12 * 3600)
        self.assertIsNone(result["max_nodes"])
        self.assertIn("QoS=normal", result["source"])

    @patch("cluster_limits._run")
    def test_debug_partition_node_limit_rejects_oversize_request(self, run):
        run.side_effect = [
            "PartitionName=debug AllowAccounts=infra01 AllowQos=normal,debug-qos MaxNodes=4 MaxTime=01:30:00 QoS=debug-qos",
            f"infra01||normal|normal\ninfra01|{cluster_limits.getpass.getuser()}|normal|normal\n",
            "normal|2:00:00|node=8\n",
            "debug-qos|2:00:00|node=4\n",
        ]
        with self.assertRaisesRegex(ValueError, "at most 4 nodes"):
            cluster_limits.query_limits("debug", 9)

    @patch("cluster_limits._run")
    def test_na_partition_qos_uses_account_default(self, run):
        run.side_effect = [
            "PartitionName=preemptable AllowAccounts=infra01 AllowQos=normal MaxNodes=UNLIMITED MaxTime=1-00:00:00 QoS=N/A",
            f"infra01||normal|normal\ninfra01|{cluster_limits.getpass.getuser()}|normal|normal\n",
            "normal|08:00:00|node=UNLIMITED\n",
        ]
        result = cluster_limits.query_limits("preemptable", 12)
        self.assertEqual(result["job_seconds"], 8 * 3600)
        self.assertIn("partitionQoS=N/A", result["source"])

    @patch("cluster_limits._run")
    def test_partition_and_job_qos_limits_are_both_applied(self, run):
        run.side_effect = [
            "PartitionName=preemptable AllowAccounts=infra01 AllowQos=normal MaxNodes=UNLIMITED MaxTime=1-00:00:00 QoS=partition-cap",
            f"infra01||normal|normal\ninfra01|{cluster_limits.getpass.getuser()}|normal|normal\n",
            "normal|06:00:00|node=UNLIMITED\n",
            "partition-cap|10:00:00|node=16\n",
        ]
        result = cluster_limits.query_limits("preemptable", 12)
        self.assertEqual(result["job_seconds"], 6 * 3600)
        self.assertEqual(run.call_count, 4)

    @patch("cluster_limits._run")
    def test_hangang_inttest_live_unlimited_limits_are_preserved(self, run):
        run.side_effect = [
            "PartitionName=intTest AllowAccounts=in0138 AllowQos=normal MaxNodes=UNLIMITED MaxTime=UNLIMITED QoS=(null)",
            f"in0138||normal|normal\nin0138|{cluster_limits.getpass.getuser()}|normal|normal\n",
            "normal|UNLIMITED|node=UNLIMITED\n",
        ]
        result = cluster_limits.query_limits("intTest", 9, account="in0138", site="hangang")
        self.assertIsNone(result["job_seconds"])
        self.assertIsNone(result["max_nodes"])

    def test_hangang_cached_docs_are_explicitly_unverified(self):
        result = cluster_limits.query_limits("intTest", 9, account="in0138", cached=True, site="hangang")
        self.assertIsNone(result["job_seconds"])
        self.assertIn("UNVERIFIED", result["source"])


if __name__ == "__main__":
    unittest.main()
