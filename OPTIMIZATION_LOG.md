# OPTIMIZATION_LOG — handoff across automatic reboots
Chronology of measurements stays in LOG.md / RESULTS.md; this file only carries "where am I" across a reboot.

## Current state (overwrite before each reboot)
- Session: local_4abb8be5-4a27-4e08-b345-4c77c1bfa620 ("KUDA/Vulkan 模型验证与优化").
- Step 38 (two-stage output layer) committed. This boot: one full run done (Unevictable 1.42 GiB) -> no more full runs; 16-layer work only.
- Next: P (decode polish) from a 16-layer decode profile; serve sampling check on the full model in the next boot.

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
