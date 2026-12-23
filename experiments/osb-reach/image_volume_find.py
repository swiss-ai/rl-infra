#!/usr/bin/env python3
"""What does the codex image volume actually mount? Run find in a sandbox.

Creates ONE sandbox with the known-working task image (the same one every
run's registry check starts) and the proven long-running entrypoint
(`tail -f /dev/null`, as pending.py — nothing exotic, so the pod reaches
Running and the platform's readiness check passes; the old find-in-the-
entrypoint hack made the sandbox exit instantly and the create 504), then
executes the find through the documented in-sandbox execd API:

  1. resolve the execd's routable address with GET /v1/sandboxes/{id}/endpoints/{port}
     — the address AND the required headers come from the platform's endpoint
     descriptor (the execd access token, the ingress header); the lifecycle
     API key is never forwarded to the sandbox service and no address is
     hardcoded beyond asking for the documented execd port;
  2. POST {endpoint}/command with the find command and read the SSE stream
     (stdout events carry the output, execution_complete ends the stream);
  3. if the stream yielded nothing, GET {endpoint}/command/{id}/logs as a
     best-effort fallback;
  4. print the delimited output, then delete the sandbox again.

The agent image volumes are a platform-side wiring (mounted into every
sandbox), so a task pod is the right place to look.

  bash experiments/osb-reach/image_volume_find.py [mount-point]
  bash experiments/osb-reach/image_volume_find.py [mount-point] --sandbox-id <id>

Default mount point: /opt/rl-tools/codex (the codex expectation). With
--sandbox-id the script creates and deletes nothing: the find runs in that
already-running sandbox (any Running sandbox does; handy when the cluster is
busy and a fresh create would 504). The OpenSandbox key comes from
OPENSANDBOX_API_KEY_FILE (default ~/.opensandbox_token); secrets are read
from files, never printed.

Reading the output:
  0.174.0/codex listed        -> the REAL image arrived: the delivery works
  a README / nothing / else   -> the PLACEHOLDER: the tag/digest mismatch
"""

import argparse
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

API = os.environ.get("OPENSANDBOX_DOMAIN", "https://opensandbox-gvisor.breithorn.svc.cscs.ch").rstrip("/") + "/v1"
TASK_IMAGE = ("rl-registry.swissai.svc.cscs.ch/rag-chatbot-ollama-langchain@"
              "sha256:ef2d1bb67abb3624f2add8655f0b3a13df8a5177cbabbd9690bc1fe447cbfdb9")
EXECD_PORT = 44772        # the documented in-sandbox execd port (asked via the endpoints API, never hardcoded as an address)
CREATE_TIMEOUT_S = 1020   # the pending.py precedent: up to 17 min for a create
READY_TIMEOUT_S = 600     # the readiness wait after a create
EXEC_TIMEOUT_MS = 60000   # the find's own execution timeout (execd kills it at this)
EXEC_DEADLINE_S = 180     # the overall wait for the SSE stream to finish
HEARTBEAT_S = 30          # one progress heartbeat per HEARTBEAT_S while a blocking call runs

key_file = os.environ.get("OPENSANDBOX_API_KEY_FILE", os.path.expanduser("~/.opensandbox_token"))


def read_key():
    key = open(key_file).read().strip()
    if not key:
        sys.exit(f"no key in {key_file}")
    return key


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def api(method, path, key_, body=None, timeout=60, accept="application/json"):
    """One lifecycle-API call (the OPEN-SANDBOX-API-KEY header belongs here and only here)."""
    req = urllib.request.Request(
        path if path.startswith("http") else API + path,
        method=method,
        data=None if body is None else json.dumps(body).encode(),
        headers={"OPEN-SANDBOX-API-KEY": key_, "Content-Type": "application/json", "Accept": accept},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode(errors="replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(errors="replace")
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        return None, f"{type(e).__name__}: {e}"


class Heartbeat:
    """Print a progress line every HEARTBEAT_S until stopped (daemon thread)."""

    def __init__(self, what):
        self.what = what
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        n = 0
        while not self.stop.wait(HEARTBEAT_S):
            n += 1
            log(f"{self.what} ({n * HEARTBEAT_S:.0f}s elapsed)")

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join(timeout=1)
        return False


def read_registry_auth():
    """The robot account credentials (name:password) for the private registry — the image auth."""
    cred_file = os.environ.get("RL_REGISTRY_CRED_FILE", os.path.expanduser("~/.rl_registry_cred"))
    try:
        line = open(cred_file).read().strip().splitlines()[0]
        name, _, password = line.partition(":")
    except OSError:
        return None, f"no credentials file at {cred_file}"
    if not name or not password:
        return None, f"malformed credentials line in {cred_file}"
    return {"username": name, "password": password}, None


def create_sandbox(key):
    """POST /sandboxes with the proven long-running entrypoint; poll until Running."""
    auth, auth_err = read_registry_auth()
    if auth_err:
        log(f"WARNING: {auth_err} (the private-registry pull may fail without the image auth!)")
    body = {
        "image": {"uri": TASK_IMAGE, **({"auth": auth} if auth else {})},
        "entrypoint": ["tail", "-f", "/dev/null"],
        "resourceLimits": {"cpu": "1", "memory": "1024Mi", "ephemeral-storage": "2Gi"},
        "secureAccess": True,
        "timeout": 600,
        "metadata": {
        "probe": "image-volume-find",
        "probe-case": "codex",
        "user": os.environ.get("USER") or os.environ.get("LOGNAME") or "unknown",
        "workload": "osb-reach",
        "run": f"image-volume-find-{os.getpid()}",
    },
    }
    with Heartbeat(f"creating the sandbox (this can take up to {CREATE_TIMEOUT_S // 60} minutes: "
                   f"the image pull + the scheduling)"):
        code, text = api("POST", "/sandboxes", key, body, timeout=CREATE_TIMEOUT_S)
    log(f"create -> {code}")
    if not code or code >= 300:
        print(text[:400])
        sys.exit("no sandbox id (the create failed or timed out)")
    try:
        doc = json.loads(text)
    except ValueError:
        sys.exit(f"create returned unparseable JSON: {text[:200]}")
    sid = doc.get("id")
    if not sid:
        sys.exit(f"no sandbox id in the create response: {text[:200]}")
    log(f"sandbox id: {sid}")
    state = ((doc.get("status") or {}).get("state"))
    if state != "Running":
        # the create returned before the pod was Running (under load); poll until it is
        log(f"create returned state {state!r}; polling until Running (up to {READY_TIMEOUT_S // 60} min)")
        deadline = time.monotonic() + READY_TIMEOUT_S
        while state != "Running" and time.monotonic() < deadline:
            time.sleep(5)
            code, text = api("GET", f"/sandboxes/{sid}", key)
            try:
                state = (json.loads(text).get("status") or {}).get("state")
            except (ValueError, AttributeError):
                state = None
            if state in ("Failed", "Terminated"):
                sys.exit(f"sandbox {sid} reached {state} before Running")
        if state != "Running":
            sys.exit(f"sandbox {sid} never reached Running within {READY_TIMEOUT_S} s")
    return sid


def resolve_execd(sid, key):
    """GET /v1/sandboxes/{id}/endpoints/{port} -> (routable address, required headers).

    The address and the headers come from the platform's endpoint descriptor; the
    lifecycle API key is never forwarded to the sandbox service (the docs' rule).
    """
    with Heartbeat(f"resolving the execd endpoint of sandbox {sid}"):
        code, text = api("GET", f"/sandboxes/{sid}/endpoints/{EXECD_PORT}", key)
    log(f"endpoints/{EXECD_PORT} -> {code}")
    if code != 200:
        print(text[:400])
        sys.exit(f"no execd endpoint for sandbox {sid} (the resolution failed)")
    try:
        doc = json.loads(text)
    except ValueError:
        sys.exit(f"endpoint resolution returned unparseable JSON: {text[:200]}")
    endpoint, headers = doc.get("endpoint"), doc.get("headers") or {}
    if not endpoint:
        sys.exit(f"no endpoint in the resolution response: {text[:200]}")
    log(f"execd endpoint: {endpoint} (required headers: {', '.join(sorted(headers)) or 'none'})")
    return endpoint, headers


def sse_payloads(resp):
    """Yield the JSON payloads of an SSE response (data: lines, blank-line separated)."""
    data = []
    while True:
        raw = resp.readline()
        if not raw:
            break
        line = raw.decode(errors="replace").rstrip("\r\n")
        if line.startswith("data:"):
            data.append(line[5:].lstrip())
        elif line == "":
            if data:
                yield "\n".join(data)
            data = []
    if data:
        yield "\n".join(data)


def exec_find(endpoint, headers, key, mount):
    """POST {endpoint}/command with the find; read the SSE stream to completion.

    stdout events carry the output; execution_complete ends; the init event's id
    (when present) is kept for the logs fallback. Returns (stdout, stderr, id, ended).
    """
    url = endpoint.rstrip("/") + "/command"
    body = {"command": f"find {mount} -maxdepth 2", "timeout": EXEC_TIMEOUT_MS, "background": False}
    out, err = [], []
    command_id, ended = None, False
    with Heartbeat(f"executing the find in the sandbox (deadline {EXEC_DEADLINE_S} s)"):
        try:
            with urllib.request.urlopen(urllib.request.Request(
                    url, method="POST", data=json.dumps(body).encode(),
                    headers={**headers, "Content-Type": "application/json",
                             "Accept": "text/event-stream"}), timeout=EXEC_DEADLINE_S) as r:
                for payload in sse_payloads(r):
                    try:
                        ev = json.loads(payload)
                    except ValueError:
                        log(f"unparseable SSE payload: {payload[:200]}")
                        continue
                    t = ev.get("type")
                    if t == "stdout":
                        out.append(ev.get("text") or "")
                    elif t == "stderr":
                        err.append(ev.get("text") or "")
                    elif t == "init":
                        command_id = ev.get("id") or command_id
                    elif t == "error":
                        log(f"exec error event: {json.dumps(ev.get('error') or ev)[:300]}")
                    elif t == "execution_complete":
                        ended = True
                    # status / execution_count / ping / result: informational, ignored
        except urllib.error.HTTPError as e:
            log(f"exec -> HTTP {e.code}: {e.read().decode(errors='replace')[:400]}")
            return "", "".join(err), command_id, ended
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            log(f"exec failed: {type(e).__name__}: {e}")
            return "", "".join(err), command_id, ended
    return "".join(out), "".join(err), command_id, ended


def read_logs(endpoint, headers, key, command_id):
    """GET {endpoint}/command/{id}/logs — documented for background commands; a
    best-effort fallback when the foreground stream yielded nothing."""
    url = f"{endpoint.rstrip('/')}/command/{command_id}/logs"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, method="GET", headers=headers),
                                    timeout=60) as r:
            return r.status, r.read().decode(errors="replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(errors="replace")
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        return None, f"{type(e).__name__}: {e}"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mount", nargs="?", default="/opt/rl-tools/codex",
                   help="the mount point to inspect (default: /opt/rl-tools/codex, the codex expectation)")
    p.add_argument("--sandbox-id", default=None,
                   help="run the find in this EXISTING sandbox instead of creating one "
                        "(no create, no delete; any Running sandbox does)")
    p.add_argument("--list", action="store_true",
                   help="list all currently active sandboxes (GET /sandboxes) and exit")
    a = p.parse_args()
    key = read_key()

    if a.list:
        log("listing the active sandboxes (GET /sandboxes, paginated)...")
        all_items = []
        page = 1
        while True:
            q = urllib.parse.urlencode({"page": page, "pageSize": 200})
            code, text = api("GET", f"/sandboxes?{q}", key, timeout=60)
            if not code or code >= 300:
                log(f"list page {page} -> {code}")
                print(text[:400])
                return 1
            try:
                doc = json.loads(text)
            except ValueError:
                print(text[:400])
                return 1
            items = doc.get("items") or doc.get("sandboxes") or (doc if isinstance(doc, list) else [])
            if not items:
                break
            all_items.extend(items)
            total = doc.get("total") or doc.get("totalCount")
            if total and len(all_items) >= int(total):
                break
            if len(items) < 200:
                break
            page += 1
        if not all_items:
            print("(no active sandboxes)")
            return 0
        print(f"{'ID':<38} {'STATE':<12} {'IMAGE':<44} {'USER/RUN'}")
        print("-" * 130)
        for it in all_items:
            sid = it.get("id", "?")
            state = ((it.get("status") or {}).get("state")) or it.get("state") or "?"
            image = (it.get("image") or {}).get("uri") or "?"
            md = it.get("metadata") or {}
            user = md.get("user") or "?"
            run = md.get("run") or "?"
            print(f"{sid:<38} {str(state):<12} {image[:44]:<44} {user}/{run}")
        print(f"\n{len(all_items)} active sandbox(es) (across {page} page(s))")
        return 0

    log(f"mount point: {a.mount}")
    log(f"task image:  {TASK_IMAGE}")
    if a.sandbox_id:
        log(f"existing sandbox: {a.sandbox_id} (no create, no delete)")
    else:
        log("entrypoint:  tail -f /dev/null (the pending.py precedent; the find runs through the execd API)")

    sid = a.sandbox_id or create_sandbox(key)
    endpoint, headers = resolve_execd(sid, key)

    stdout, stderr, command_id, ended = exec_find(endpoint, headers, key, a.mount)
    if not ended:
        log("the SSE stream ended without execution_complete (EOF without a terminal event "
            "does not indicate success)")

    if not stdout and command_id:
        log(f"no stdout from the stream; trying the logs fallback for command {command_id}")
        code, text = read_logs(endpoint, headers, key, command_id)
        log(f"logs -> {code}")
        if code == 200 and text.strip():
            stdout = text

    print(f"\n===== the find output (find {a.mount} -maxdepth 2) =====")
    print(stdout or "(no output)")
    if stderr.strip():
        print("===== stderr =====")
        print(stderr)
    print(f"===== end of the find output =====\n")

    if "0.174.0/codex" in stdout:
        verdict = "the REAL image arrived: the delivery works"
    elif not stdout.strip() or stdout.strip() == "(no output)":
        verdict = "nothing found (the volume is empty or missing)"
    elif "README" in stdout:
        verdict = "the PLACEHOLDER: the tag/digest mismatch"
    else:
        verdict = "unexpected content (see the listing above)"
    log(f"verdict: {verdict}")

    if not a.sandbox_id:
        log("deleting the sandbox...", end="")
        code, _ = api("DELETE", f"/sandboxes/{sid}", key)
        print(f" DELETE -> {code}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
