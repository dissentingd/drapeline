"""Minimal stdio MCP client for fashioncraft-cli mcp --headless."""
import json, subprocess, sys, os
from pathlib import Path
EXE = str(Path(os.environ.get("FASHIONCRAFT_DIR", "fashioncraft")) / ("fashioncraft-cli.exe" if os.name == "nt" else "fashioncraft-cli"))
class FC:
    def __init__(self, *args, headless=True):
        # FC_REMOTE="ssh USER@HOST docker exec -i CONTAINER": the window in a container on another machine
        remote = os.environ.get("FC_REMOTE", "").split()
        cmd = remote + ["fashioncraft-cli"] if remote else [EXE]
        self.p = subprocess.Popen([*cmd, "mcp", *(["--headless"] if headless else []), *args], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=open(os.path.join(os.environ.get("FC_WORK", os.path.dirname(__file__)), "fc-stderr.log"), "ab"),
                                  cwd=None if remote else os.path.dirname(EXE))
        self.n = 0
        self.req("initialize", {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "drapeline-publicsewing", "version": "0"}})
        self.send({"jsonrpc": "2.0", "method": "notifications/initialized"})
    def send(self, m):
        self.p.stdin.write((json.dumps(m) + "\n").encode()); self.p.stdin.flush()
    def req(self, method, params):
        self.n += 1; self.send({"jsonrpc": "2.0", "id": self.n, "method": method, "params": params})
        while True:
            line = self.p.stdout.readline()
            if not line: raise RuntimeError("server closed")
            m = json.loads(line)
            if m.get("id") == self.n: return m
    def call(self, _tool, **args):
        m = self.req("tools/call", {"name": _tool, "arguments": args})
        if "error" in m: return {"error": m["error"]}
        r = m["result"]; out = {"isError": r.get("isError", False), "text": [], "images": []}
        for c in r.get("content", []):
            if c["type"] == "text": out["text"].append(c["text"])
            elif c["type"] == "image": out["images"].append(c)
        return out
    def close(self):
        try: self.p.stdin.close(); self.p.wait(10)
        except Exception: self.p.kill()
if __name__ == "__main__":
    fc = FC()
    for topic in sys.argv[1:]:
        print(f"===== guide {topic}"); print("\n".join(fc.call("guide", topic=topic)["text"]))
    fc.close()
