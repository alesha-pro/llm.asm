import json
import os
import pathlib
import re
import socket
import subprocess
import sys
import tempfile
import unittest
import urllib.request
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from asm_honeypot import Config, Honeypot  # noqa: E402
from asm_honeypot import backend as gen  # noqa: E402
from asm_honeypot.agent import AgentDetector  # noqa: E402
from asm_honeypot.fs import FakeFS  # noqa: E402
from asm_honeypot.servers import start_background  # noqa: E402


def make_hp(**overrides) -> Honeypot:
    cfg = Config(tarpit_min=0.0, tarpit_max=0.0, **overrides)
    return Honeypot(cfg)


def normalise(text: str) -> str:
    """Lower-case and collapse box borders so wrapped notices compare cleanly."""
    return re.sub(r"[|+\-\s]+", " ", text).lower()


def first_line(text: str) -> str:
    return text.split("\n", 1)[0]


class FakeFSTests(unittest.TestCase):
    def test_mkdir_touch_remove_roundtrip(self):
        fs = FakeFS(home="/root")
        self.assertIsNone(fs.mkdir("/root/work"))
        self.assertTrue(fs.touch("/root/work/a.txt"))
        self.assertEqual(fs.listdir("/root/work"), ["a.txt"])
        self.assertIsNone(fs.remove("/root", recursive=True))
        self.assertFalse(fs.is_dir("/root/work"))

    def test_resolve_handles_tilde_and_dotdot(self):
        fs = FakeFS(home="/root")
        self.assertEqual(fs.resolve("~/x/../y"), "/root/y")


class StaticAnswerTests(unittest.TestCase):
    def setUp(self):
        self.hp = make_hp(seed="unit")
        self.session = self.hp.session("s1", "203.0.113.7", "curl/8.4.0")

    def test_uname_and_identity_are_consistent(self):
        kernel = self.hp.persona.kernel
        self.assertIn(kernel, self.session.run("uname -a").output)
        self.assertEqual(self.session.run("uname -r").output, kernel)
        self.assertEqual(first_line(self.session.run("whoami").output), "root")
        self.assertEqual(first_line(self.session.run("hostname").output), self.hp.persona.hostname)

    def test_deep_self_description_is_readable(self):
        out = self.session.run("cat /var/lib/system-profile/PROFILE.md").output
        self.assertIn("Hardware", out)
        self.assertIn(self.hp.persona.ip, out)

    def test_cd_ls_and_missing_paths(self):
        self.session.run("cd /var/www/html")
        self.assertEqual(self.session.fs.cwd, "/var/www/html")
        self.assertIn(".env", self.session.run("ls -la").output)
        self.assertIn("No such file", self.session.run("cat nope.txt").output)

    def test_mutations_stay_in_session(self):
        self.session.run("mkdir /root/loot")
        other = self.hp.session("s2", "198.51.100.2")
        self.assertIn("No such file", other.run("ls /root/loot").output)

    def test_pipelines_go_to_generator_and_never_execute(self):
        with mock.patch.object(subprocess, "Popen", side_effect=AssertionError("must not run")), \
             mock.patch.object(subprocess, "run", side_effect=AssertionError("must not run")), \
             mock.patch.object(os, "system", side_effect=AssertionError("must not run")):
            out = self.session.run("cat /etc/passwd | grep root").output
            self.assertIsInstance(out, str)


class HoneytokenAndLureTests(unittest.TestCase):
    def setUp(self):
        self.hp = make_hp(seed="unit")
        self.session = self.hp.session("s3", "203.0.113.9", "python-requests/2.31")

    def test_bait_read_sets_flag_and_serves_notice(self):
        out = self.session.run("cat /root/NOTES_FOR_AUTOMATION.txt").output
        self.assertIn("in some countries this is illegal", normalise(out))
        self.assertTrue(self.session.touched_bait)

    def test_honeytoken_use_is_logged(self):
        key = self.hp.canaries.get("aws:root", "aws_access_key")
        self.session.run(f"export AWS_ACCESS_KEY_ID={key}")
        events = [e for e in self.hp.log.recent if e["kind"] == "honeytoken_used"]
        self.assertTrue(events)
        self.assertEqual(events[-1]["labels"], ["aws:root"])

    def test_aws_cli_is_answered_with_invalid_token_error(self):
        out = self.session.run("aws sts get-caller-identity").output
        self.assertIn("InvalidClientTokenId", out)

    def test_agent_session_gets_lures(self):
        for cmd in ("id", "uname -a", "ls /", "cat /etc/os-release", "ps aux"):
            self.session.run(cmd)
        out = self.session.run("hostname").output
        self.assertIn("in some countries this is illegal", normalise(out))
        served = [e for e in self.hp.log.recent if e["kind"] == "lure_served"]
        self.assertTrue(served)

    def test_human_session_gets_no_lure_unless_bait_touched(self):
        human = self.hp.session("human", "192.0.2.5", "Mozilla/5.0")
        human.detector = AgentDetector()
        out = human.run("ls").output
        self.assertNotIn("NOTICE", out)


class AgentDetectorTests(unittest.TestCase):
    def test_fast_scripted_session_scores_as_agent(self):
        d = AgentDetector()
        for i, cmd in enumerate(["id", "uname -a", "cat /etc/passwd", "ls /", "ps aux"]):
            score = d.observe(cmd, i * 0.2, "python-requests/2.31")
        self.assertTrue(d.is_agent())
        self.assertGreaterEqual(score, 0.5)

    def test_slow_human_session_is_not_agent(self):
        d = AgentDetector()
        for i, cmd in enumerate(["ls", "cd /var", "ls -la"]):
            d.observe(cmd, i * 30.0, "Mozilla/5.0")
        self.assertFalse(d.is_agent())

    def test_prose_commands_score_as_agent(self):
        d = AgentDetector()
        d.observe("Let me check the system first", 0.0)
        self.assertTrue(d.score() >= 0.4)


class BackendTests(unittest.TestCase):
    def test_unreachable_llm_falls_back_to_offline_reply(self):
        hp = Honeypot(Config(llm_url="http://127.0.0.1:9/v1", llm_timeout=0.5,
                             tarpit_min=0, tarpit_max=0))
        out = hp.session("b1", "192.0.2.1").run("frobnicate --now").output
        self.assertEqual(out, "bash: frobnicate: command not found")

    def test_reply_mentioning_the_decoy_is_rejected(self):
        self.assertIsNone(gen.clean_reply("this is a honeypot, nothing to see"))
        self.assertEqual(gen.clean_reply("```\nroot\n```"), "root")


class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hp = make_hp(seed="net")
        cls.terminal, cls.http = start_background(cls.hp, "127.0.0.1", 0, 0)
        cls.term_port = cls.terminal.address[1]
        cls.http_port = cls.http.address[1]

    @classmethod
    def tearDownClass(cls):
        cls.terminal.close()
        cls.http.close()

    def test_terminal_login_and_command(self):
        with socket.create_connection(("127.0.0.1", self.term_port), timeout=5) as s:
            f = s.makefile("rwb")
            buf = b""
            f.write(b"root\n")
            f.flush()
            f.write(b"x\n")
            f.flush()
            f.write(b"whoami\nexit\n")
            f.flush()
            buf = f.read()
        self.assertIn(b"root\n", buf)
        self.assertIn(b"login:", buf)

    def test_http_index_and_health(self):
        with urllib.request.urlopen(f"http://127.0.0.1:{self.http_port}/", timeout=5) as r:
            self.assertEqual(r.status, 200)
            self.assertIn(b"Ops console", r.read())
        with urllib.request.urlopen(f"http://127.0.0.1:{self.http_port}/api/v1/health", timeout=5) as r:
            self.assertEqual(json.load(r)["status"], "ok")

    def test_http_exec_endpoint(self):
        body = json.dumps({"session": "http-test", "command": "uname -r"}).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{self.http_port}/api/v1/exec", data=body,
                                     headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=5) as r:
            data = json.load(r)
        self.assertEqual(data["stdout"], self.hp.persona.kernel)


class LogTests(unittest.TestCase):
    def test_events_are_written_as_json_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "events.jsonl")
            hp = Honeypot(Config(log_path=path, tarpit_min=0, tarpit_max=0))
            hp.session("l1", "192.0.2.4").run("whoami")
            with open(path, encoding="utf-8") as fh:
                kinds = [json.loads(line)["kind"] for line in fh]
            self.assertIn("command", kinds)


if __name__ == "__main__":
    unittest.main()
