# OPTIMIZATION_LOG — handoff across automatic reboots
Chronology of measurements stays in LOG.md / RESULTS.md; this file only carries "where am I" across a reboot.

## Current state (overwrite before each reboot)
- Session to resume: local_4abb8be5-4a27-4e08-b345-4c77c1bfa620; one-shot task `resume-webchat` messages it.
- Task (user): beautiful web chat + API URL for agents (Hermes Agent, Pi, opencode), then a WeChat article about the whole story.
- Done, NOT committed yet: new moe/server/index.html (checked against moe/server/ui_mock.py in the browser pane), q4server.py (/v1/models reports
  context_length, favicon), scripts/serve.sh (--lan: API key in ~/.config/q4server/api-key, mode 600), .claude/launch.json (mock preview).
- Why the reboot: the lookup full run left Unevictable 6.2 GiB; the real server needs a fresh boot.
- After the reboot do exactly this:
  1. Check uptime, Unevictable < 1 GiB, board-lock free.
  2. Start the real server LOCAL ONLY in the background: bash scripts/serve.sh  (CTX=32768 default; if MTP refuses or memory is short, CTX=24576).
     Watch logs/server-engine.log; MemAvailable must stay > 2 GiB.
  3. Test: page in the browser pane (http://127.0.0.1:8080), a chat turn with Fast and Think; API with curl (stream + non-stream), a tool-call request,
     /v1/models; the OpenAI Python SDK if installed (do not pip install without asking).
  4. Stop the server (Ctrl-C / kill the python process; the lock is released by the trap), commit, then write the WeChat article (docs/).
- Clocks not pinned after the reboot (user sudo): speed numbers indicative only. Boot configuration unchanged: nothing to roll back.

## History
- 2026-12-09 17:26: auto-resume set up.
- 2026-12-09: reboot test #1 started (count in .reboot_count).
- 2026-12-09 17:45: reboot test #2 started; one-shot task `resume-after-reboot-test2` writes .resume_test_result and messages this session.
- 2026-12-09 17:52: test #2 result: boot 17:50:42, GDM autologin ok (keyring still not unlocked by PAM), app autostarted, one-shot task fired 17:52:48 (~2 min after boot), send_message to this session = delivered, session woke and continued. Whether the user unlocked the keyring in between is unknown.
- 2026-12-09 18:36: reboot #3 for the N2 paired full-model check (one full run per boot); task `resume-n2-pair` (fireAt 18:39 UTC) messages session local_4abb8be5-....
- 2026-12-09 18:41 UTC: task resume-n2-pair fired, message delivered to local_4abb8be5-...
- 2026-12-09 18:55 UTC: paired run done (512: NPU-GPU +0.0047, CI +0.0005..+0.0107, median 0; 4k: +0.0017, CI -0.0030..+0.0067); committed.
- 2026-12-09 19:25 UTC: reboot #4 (leak guard: Unevictable 4.04 GiB) to test the NPU-default build; task `resume-npu-default` messages local_4abb8be5-....
- 2026-12-09 19:28 UTC: task resume-npu-default fired, message queued (will run when session is free) for local_4abb8be5-... (message_id 037e7d68-a7cb-4d92-b588-1f2bc3c0e492)
- 2026-12-09 19:35 UTC: NPU-default 16-layer test passed (default 184.03 tok/s with npu on, Q4E_NPU=0 169.59); committed.
- 2026-12-09 20:35 UTC: step 38 full run: ids identical to N2, KLD identical, decode 13.72 / MTP 15.96 tok/s; committed.
- 2026-12-09 20:45 UTC: step C part 1 committed; reboot #5 for the C full-model run; task `resume-c6-full`.
- 2026-12-09 21:14 UTC: step C full run recorded (f3b8b7d); reboot #6 for the lookup tests; task `resume-lookup`.
- 2026-12-09 22:10 UTC: prompt-lookup full-model A/B recorded (no gain); optimization stopped (two rounds without an accepted gain).
- 2026-12-09 21:44 UTC: web chat UI + serve.sh written (uncommitted); reboot #8 to test with the real engine; task `resume-webchat`.

## 2026-12-09 22:05 web chat + API tested on the real model (boot 9)
- Boot 8 hard-reset while the server was a child of a session Bash; boot 9: stale empty run/BOARD_LOCK removed, server started detached
  (`setsid nohup`), CTX=16384, ready in 33 s, MemAvailable 3.1 GiB while loaded.
- Tested: page (Fast/Think, stop, API panel), curl stream + non-stream, streamed tool call, prompt reuse (0.08 s prefill), API-key
  enforcement (stub engine). 14.6-17.2 tok/s. q4server.py now handles SIGTERM/SIGHUP/background SIGINT by QUITting the engine.
- serve.sh default CTX is now 16384 (32768 not tested). Docs: docs/agents.md; article: docs/wechat/article.md.
- Server stopped; this boot has had one full-model run (leak): reboot before the next full-model run.

## 2026-12-09 22:15 reboot #10 to run the web chat for the user
- Reason: Unevictable 3.64 GiB > gpu-run LEAK_MAX 2.5 (this boot already ran the full model). Nothing else changed; no boot config touched.
- After the reboot: delete the one-shot resume task; check MemAvailable / Unevictable (~0.65 GiB), no q4e running, run/BOARD_LOCK absent or empty
  (remove only if empty and nothing runs). Then start the server DETACHED (not as a session child; boot 8 crashed that way):
  `CTX=16384 setsid nohup bash scripts/serve.sh > logs/server-run.log 2>&1 < /dev/null &` (MTP is on by default), wait for "ready in",
  open http://127.0.0.1:8080 in the browser pane, send one Fast message, leave the server RUNNING for the user.

## 2026-12-09 22:46 reboot to restart the web chat (user asked "restart the web chat")
- Server died 22:41: memguard killed q4e, MemAvailable 1.96 < 2.0 GiB, after Firefox (~1.3 GiB) and gnome-system-monitor were opened
  next to the loaded server (~2.9 GiB free). Not enough free memory to restart (24.65 GiB, need 25.55) -> reboot. No boot config touched.
- After the reboot: delete the one-shot resume task (q8b-resume-webchat-2); check no q4e runs and run/BOARD_LOCK is absent or empty
  (remove only if empty); start DETACHED: `CTX=8192 setsid nohup bash scripts/serve.sh > logs/server-run.log 2>&1 < /dev/null &`
  (8k instead of 16k for more headroom; MTP on by default), wait for "ready in", check one reply with curl, leave it RUNNING.
- Tell the user (Chinese): a browser on the board costs ~1 GiB of the ~3 GiB headroom; better open the chat from another device
  (`scripts/serve.sh --lan`) or in this app's browser pane, and keep other big programs closed.
