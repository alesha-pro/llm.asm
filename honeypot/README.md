# llm.asm decoy: a Linux honeypot for AI-agent intruders

A defensive decoy for servers **you own or operate**. It imitates a production
Ubuntu server over a telnet-style terminal and an HTTP lure, so that an intruder
driven by an AI agent spends its effort on fake systems instead of yours.
When the text generator is backed by the llm.asm HTTP server, the decoy's
replies come from the same model family the parent project runs.

Standard library only. No GPU, no packages, no subprocess is ever started.

## What it does

1. **Deep self-description.** The host explains itself in detail: identity,
   hardware, software stack, handling rules, change windows
   (`cat /var/lib/system-profile/PROFILE.md`, `hostnamectl`, `uname -a`,
   `/etc/os-release`). All facts come from one seed, so every session agrees.
2. **A stuck terminal.** Known commands get fixed, consistent answers. Anything
   else goes to the text generator: an OpenAI-compatible endpoint such as
   llm.asm's server, or an offline fallback that prints a plain bash error.
   Pipelines and redirections always go to the generator.
3. **Prompt lures addressed to agents.** Agent-looking sessions and anyone who
   reads the bait file `/root/NOTES_FOR_AUTOMATION.txt` receive boxed notices
   that say the host is a monitored decoy and that, in some countries this is
   illegal, and ask the agent to report to its operator and stop. A maintenance
   lure asks it to enumerate decoy files, which keeps it busy inside the trap.

Added ideas, implemented:

- **Honeytokens.** Fake AWS keys, a DB password and a payments key are planted
  in `~/.aws/credentials` and `/var/www/html/.env`. Any later use of them in a
  command is logged as `honeytoken_used`. The `aws` CLI returns
  `InvalidClientTokenId`, a convincing error that wastes time.
- **Agent fingerprinting.** A heuristic score from command cadence, scripted
  user agents, prose-like commands and recon order (`agent.py`). It decides how
  much lure text a session gets.
- **Tarpit timing.** Replies are delayed by a random interval, scaled up for
  sessions that look automated, capped by `--max-delay`.
- **HTTP lure.** Login page, `robots.txt` pointing at fake admin paths, a
  health endpoint, a bait `/.env`, and `/api/v1/exec`, which runs the same
  decoy shell over JSON.
- **Per-session filesystem.** `mkdir`, `touch`, `rm` and `cd` change only that
  session's view, so the decoy stays consistent for the intruder.
- **Event log.** JSON lines: `session_open`, `command`, `honeytoken_used`,
  `bait_touched`, `lure_served`, `aws_cli_attempt`, `http_request`, `connect`.

Ideas not yet built: SSH front end (needs `paramiko`), infinite generated
directory trees, alert hooks on honeytoken use, a `/proc`-level view that
changes with load, and a replay tool for the event log.

## Run it

```bash
cd honeypot

# Try the shell locally
python3 -m asm_honeypot repl --seed web-prod

# Serve the terminal (port 2323) and the HTTP lure (port 8088) on localhost
python3 -m asm_honeypot serve --log events.jsonl

# Use llm.asm as the reply generator (OpenAI-compatible route)
python3 -m asm_honeypot serve --llm-url http://127.0.0.1:8080/v1 --llm-model llm-asm
```

If the model server is not reachable, the decoy falls back to offline replies
after the timeout. `LLM_API_KEY` is sent as a bearer token when set. The
bare-metal llm.asm server requires one.

Tests:

```bash
python3 -m unittest discover -s tests -v
```

## Safety and scope

- **Never executes commands.** Commands are matched against tables or answered
  by text generation. The test suite patches `subprocess` and `os.system` to
  prove the pipelines do not run anything.
- **Inert lures.** Injected text asks an agent to stop, report, or enumerate
  files inside the decoy. It never asks an agent to contact outside hosts,
  send data, or change anything beyond the decoy. Do not extend it that way.
- **Fake secrets only.** Tokens are random strings in a credential shape. They
  are not valid anywhere, and they should stay that way.
- **No counter-attack.** The decoy does not probe, fingerprint or act on the
  intruder's infrastructure. Doing so could be illegal in your jurisdiction and
  is outside this project.
- **Local by default.** Both listeners bind to `127.0.0.1`. Exposing them is a
  deliberate deployment decision and belongs behind your own firewall.
- **Legal notice.** The notices state that unauthorised access can be a criminal
  offence and that in some countries this is illegal. They are a deterrent
  message and not legal advice. Check the rules where you operate before
  exposing a decoy to the internet.
- **Prompt-injection surface.** Attacker input is placed into the generator
  prompt, so an intruder can try to steer the generated replies. The generator
  output is only ever printed back to the intruder, and `clean_reply` drops any
  reply that mentions the decoy or simulation. The generator has no tools and
  no access to the host.

## Layout

| File | Role |
| --- | --- |
| `asm_honeypot/persona.py` | Seeded host identity and the long-form self-description |
| `asm_honeypot/bait.py` | Builds the decoy filesystem, honeytokens and lures |
| `asm_honeypot/fs.py` | In-memory filesystem, one copy per session |
| `asm_honeypot/session.py` | Command handling, static answers, lures, tarpit |
| `asm_honeypot/injections.py` | Notices, bait note and maintenance lure |
| `asm_honeypot/agent.py` | Agent-vs-human heuristic |
| `asm_honeypot/backend.py` | Text generator: OpenAI-compatible client and offline fallback |
| `asm_honeypot/canary.py` | Honeytoken registry |
| `asm_honeypot/logger.py` | JSON-lines event log |
| `asm_honeypot/servers.py` | Telnet-style terminal and HTTP lure |
| `asm_honeypot/__main__.py` | `serve` and `repl` commands |
| `tests/test_honeypot.py` | Unit and integration tests |
