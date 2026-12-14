# OPTIMIZATION_LOG — handoff across automatic reboots
Chronology of measurements stays in LOG.md / RESULTS.md; this file only carries "where am I" across a reboot.

## Current state (overwrite before each reboot)
- Session to resume: local_707adc58-3a2d-46aa-ba89-9ffc883f4731; one-shot task `q8b-resume-iqspeed-1` messages it.
- Task (user, 2026-12-13): optimize IQ3_S / IQ2_XS prefill + decode as far as possible, keep the best settings per model, update GitHub,
  write a second WeChat article (Chinese) comparing the best of Q4_K_M / IQ3_S / IQ2_XS with web-app screenshots, push everything.
- Done + committed (55a8e4e): IQ decode kernels v2 + AccSat, grouped IQ prefill kernels (gen_iq_moe_g.py, per-type R:NT), moe_q4_dn_i8,
  DENSE6 auto for the IQ2_XS file + Q8_0 copies for the NPU prefill. Production image build-vk-turnip/ops_vkk.q8b and build-llm-vk/q4e are current.
- Full-model results so far (logs/moe/iqspeed/full-*.log): IQ2_XS plain 14.83, MTP 16.76 tok/s, prefill 3k/10k 68.1/64.9, KLD decode 0.1731 / prefill 0.1781.
- Why the reboot: the IQ2_XS full run leaked Unevictable 0.61 -> 2.80 GiB (> gpu-run limit 2.5); one full run per boot. No boot config touched.
- Not committed: RESULTS.md type-label fix, docs/wechat/iq-article.md draft (placeholders __FIRST_TABLE__ etc.).
- After the reboot: delete task q8b-resume-iqspeed-1; check Unevictable < 1 GiB, no q4e running, run/BOARD_LOCK (take gpu again).
  Then the remaining full runs, one per boot unless Unevictable stays < 2.5 GiB after a run (script: same command as logs/moe/iqspeed/full-summary.log):
  1. IQ3_S default -> logs/moe/iqspeed/full-iq3s.log   2. IQ3_S with Q4E_DENSE6=1 -> full-iq3s-d6.log   3. Q4_K_M -> full-q4km.log
  Command: Q4E_MARGIN_GB=2 Q4E_GPU_HEAP_GB=24 LD_PRELOAD=build-llm-vk/heapshim.so bash scripts/gpu-run.sh -- build-llm-vk/q4e MODEL
  build-vk-turnip/ops_vkk.q8b --mtp --draft-vocab moe/engine/draft-vocab.bin --ctx 12288 --cap-gb 24 --kld logs/moe/quality/kld-exact-512.bin
  --kld-both --prompts logs/moe/attn/prompts-s32.ids --gen 128   (run in the background).
  4. Then web-app screenshots (serve.sh detached, browser pane; screenshots land in ~/.claude/projects/-home-radxa-q8b-kuda/<cli-session>/tool-results/),
  RESULTS.md / LOG.md, article, commit, push.
- Clocks not pinned (user sudo): speed numbers indicative only.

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
- 2026-12-13 22:42 UTC: reboot #10 (count file) for the IQ full-model runs (leak 2.80 GiB after the IQ2_XS run); task q8b-resume-iqspeed-1.
- 2026-12-14 07:29 UTC: boot at 07:24 (reboot #10 done), Unevictable 0.63 GiB; resumed in session local_707adc58; IQ3_S full run started.
- 2026-12-14 08:10 UTC: all full runs done on boot 07:24 (IQ3_S, IQ3_S dense6, Q4_K_M), screenshots taken, server stopped; IQ3_S dense6 made default; docs + article written, committed and pushed. No reboot pending.
