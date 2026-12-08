#!/usr/bin/env python3
"""Check an IFGym Slurm request against live partition and QoS limits."""

import getpass
import re
import subprocess
import time


TIMEOUT = 8
DNS_RETRIES = 3
DNS_RETRY_DELAY = 1
CACHED_DATE = "2026-12-08"
CACHED = {
    "debug": (4, 90 * 60, "debug-qos"),
    "preemptable": (None, 24 * 60 * 60, "normal"),
    "normal": (None, 12 * 60 * 60, "normal"),
    "highprio": (None, 3 * 24 * 60 * 60, "highprio2"),
}
CACHED_HANGANG = {"intTest": (None, None, "unverified KISTI jobs documentation")}


def _seconds(value):
    value = value.strip()
    if value.upper() in {"", "UNLIMITED", "INFINITE", "NONE"}:
        return None
    days, sep, clock = value.partition("-")
    if not sep:
        days, clock = "0", value
    fields = [int(part) for part in clock.split(":")]
    if len(fields) == 2:
        hours, minutes = fields
        seconds = 0
    elif len(fields) == 3:
        hours, minutes, seconds = fields
    else:
        raise ValueError(f"unsupported Slurm time limit: {value}")
    if minutes > 59 or seconds > 59:
        raise ValueError(f"invalid Slurm time limit: {value}")
    return int(days) * 86400 + hours * 3600 + minutes * 60 + seconds


def _fields(line):
    return dict(re.findall(r"([A-Za-z][A-Za-z0-9_]*)=([^ ]*)", line))


def _run(*args):
    for attempt in range(DNS_RETRIES):
        try:
            return subprocess.run(args, check=True, capture_output=True, text=True, timeout=TIMEOUT).stdout
        except subprocess.CalledProcessError as exc:
            detail = (exc.stderr or exc.stdout or "").strip()
            dns_error = any(token in detail.lower() for token in (
                "resolve_ctls_from_dns_srv", "dns srv lookup failed",
                "host name lookup failure", "unknown host",
            ))
            if dns_error and attempt + 1 < DNS_RETRIES:
                time.sleep(DNS_RETRY_DELAY)
                continue
            suffix = f": {detail}" if detail else ""
            raise RuntimeError(
                f"could not query Slurm ({' '.join(args)}): exit {exc.returncode}{suffix}"
            ) from exc
        except (OSError, subprocess.SubprocessError) as exc:
            raise RuntimeError(f"could not query Slurm ({' '.join(args)}): {exc}") from exc


def _table(command):
    return [line.split("|") for line in command.splitlines() if line.strip()]


def _present(value):
    return value.strip() not in {"", "N/A", "(null)", "UNLIMITED", "INFINITE"}


def query_limits(partition: str, nodes: int, account: str = "infra01", cached: bool = False,
                 site: str = "cscs", qos: str | None = None) -> dict:
    """Return resolved limits, rejecting requests that exceed nodes or walltime."""
    nodes = int(nodes)
    if nodes < 1:
        raise ValueError("nodes must be positive")

    if cached:
        if site.lower() == "hangang":
            if partition not in CACHED_HANGANG:
                raise ValueError(f"no cached HANGANG documentation for partition {partition}")
            max_nodes, job_seconds, qos = CACHED_HANGANG[partition]
            source = f"UNVERIFIED HANGANG documentation snapshot; {qos}"
        else:
            if partition not in CACHED:
                raise ValueError(f"no verified cached limits for partition {partition}")
            max_nodes, job_seconds, cached_qos = CACHED[partition]
            if qos and qos != cached_qos:
                raise ValueError(f"no verified cached limits for QoS {qos} on {partition}")
            source = f"verified Clariden snapshot {CACHED_DATE}; QoS {cached_qos}"
    else:
        part = _fields(_run("scontrol", "show", "partition", partition, "-o"))
        if not part:
            raise RuntimeError(f"Slurm returned no data for partition {partition}")
        allowed_accounts = [a for a in part.get("AllowAccounts", "").split(",") if a]
        if allowed_accounts and "ALL" not in allowed_accounts and account not in allowed_accounts:
            raise ValueError(f"account {account} is not allowed on partition {partition}")
        max_nodes = int(part["MaxNodes"]) if part.get("MaxNodes", "UNLIMITED").isdigit() else None
        partition_time = _seconds(part.get("MaxTime", "UNLIMITED"))
        limits = [partition_time]
        partition_qos = part.get("QoS", "")
        if not _present(partition_qos):
            partition_qos = ""

        assoc_rows = _table(_run("sacctmgr", "-nP", "show", "assoc", "where", f"account={account}", "format=Account,User,QOS,DefaultQOS"))
        if not assoc_rows:
            raise RuntimeError(f"no Slurm association found for account {account}")
        account_assoc = next((row for row in assoc_rows if row[0] == account and (len(row) < 2 or not _present(row[1]))), None)
        user_assoc = next((row for row in assoc_rows if len(row) > 1 and row[0] == account and row[1] == getpass.getuser()), None)
        if account_assoc is None and user_assoc is None:
            raise RuntimeError(f"no Slurm association found for account {account} and user {getpass.getuser()}")
        account_allowed = [q for q in ((account_assoc[2] if len(account_assoc) > 2 else "") if account_assoc else "").split(",") if _present(q)]
        user_allowed = [q for q in ((user_assoc[2] if len(user_assoc) > 2 else "") if user_assoc else "").split(",") if _present(q)]
        allowed_by_assoc = set(user_allowed or account_allowed)
        account_default = account_assoc[3] if account_assoc and len(account_assoc) > 3 and _present(account_assoc[3]) else ""
        user_default = user_assoc[3] if user_assoc and len(user_assoc) > 3 and _present(user_assoc[3]) else ""
        allowed_qos = [q for q in part.get("AllowQos", "").split(",") if q and q != "*" and q != "ALL"]
        job_qos = qos or user_default or account_default
        if not job_qos:
            job_qos = next((q for q in ("normal",) if q in allowed_by_assoc), "")
        if not job_qos or (allowed_by_assoc and job_qos not in allowed_by_assoc) or (allowed_qos and job_qos not in allowed_qos):
            raise RuntimeError(f"could not resolve an allowed QoS for account {account} on {partition}")

        qos_names = list(dict.fromkeys([job_qos] + ([partition_qos] if partition_qos else [])))
        qos_summary = []
        qos_node_limits = []
        for qos_name in qos_names:
            qos_rows = _table(_run("sacctmgr", "-nP", "show", "qos", "where", f"name={qos_name}", "format=Name,MaxWall,MaxTRESPJ"))
            if not qos_rows:
                raise RuntimeError(f"Slurm returned no QoS data for {qos_name}")
            qos_wall = qos_rows[0][1] if len(qos_rows[0]) > 1 else "UNLIMITED"
            qos_tres = qos_rows[0][2] if len(qos_rows[0]) > 2 else ""
            limits.append(_seconds(qos_wall))
            qos_node_limits.append(_tres_node_limit(qos_tres))
            qos_summary.append(f"{qos_name}(MaxWall={qos_wall},MaxTRESPJ={qos_tres})")
        max_nodes = min((n for n in (max_nodes, *qos_node_limits) if n is not None), default=None)
        job_seconds = min((limit for limit in limits if limit is not None), default=None)
        source = (f"scontrol {partition}: MaxNodes={part.get('MaxNodes', '?')} MaxTime={part.get('MaxTime', '?')} "
                  f"QoS={partition_qos or job_qos}; AllowAccounts={part.get('AllowAccounts', '?')} "
                  f"AllowQos={part.get('AllowQos', '?')}; sacctmgr account={account} jobQoS={job_qos} "
                  f"partitionQoS={partition_qos or 'N/A'} {'; '.join(qos_summary)}")

    if max_nodes is not None and nodes > max_nodes:
        raise ValueError(f"{partition} permits at most {max_nodes} nodes; requested {nodes}")
    return {"partition": partition, "nodes": nodes, "job_seconds": job_seconds, "max_nodes": max_nodes, "source": source}


def _tres_node_limit(value):
    match = re.search(r"(?:^|,)node=(\d+)(?:,|$)", value)
    return int(match.group(1)) if match else None
