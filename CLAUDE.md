# q8b-kuda — notes for Claude Code (runs ON the Radxa Dragon Q8B)

Project rules and state: `notes/q8b-handoff.md` (read first), `PROTOCOL.md`, `RESULTS.md`, `LOG.md`.
Standing rules from there stay in force: reply to the user in Chinese; code/logs/files in English; never type or store
passwords; the user runs every `sudo`; ask before downloads (state file, source, size), installs, anything leaving the LAN;
never claim a result you did not run; one commit per step.

## 重启流程 (auto-resume，恢复的是桌面应用里的这个会话，不启动其它 Claude Code)
- 需要重启时，不要让我手动重启。按顺序做：
  1. 把当前步骤、已完成的改动、benchmark 结果、重启后要验证的内容写入 `OPTIMIZATION_LOG.md`
  2. 用 `mcp__scheduled-tasks__create_scheduled_task` 创建一个一次性任务（`fireAt` = 现在 + 约 3 分钟；应用没开时会在下次启动后补跑）。
     任务提示词必须自包含：先读 `/home/radxa/q8b-kuda/OPTIMIZATION_LOG.md` 和 `CLAUDE.md`，然后用 `send_message` 把
     “板子刚重启完（自动恢复），请读 OPTIMIZATION_LOG.md，验证状态后继续下一步”发给本会话的 id（写入当前 session id），再结束。
     如果发送失败，任务自己按日志继续工作并在日志里记下这一点。
  3. 执行 `~/bin/reboot-and-resume.sh`（只会 `sudo -n systemctl reboot`，最多 20 次，有 `DONE` 文件时拒绝）
- 开机后需要 GNOME 登录会话（桌面应用随登录自启：`~/.config/autostart/claude-desktop.desktop`）。
- 重启后先读 `OPTIMIZATION_LOG.md`，确认系统状态，再继续。恢复后删除/禁用那个一次性任务。
- 重启会丢失：`scripts/pin-clocks.sh pin` 的时钟锁定、`sysctl kernel.dmesg_restrict=0`。这两项需要我的 sudo，
  不要自己尝试；需要时在会话里告诉我，或在日志里写明“测量前需要用户重新锁频”。没有锁频的测量不算数（见 PROTOCOL.md）。
- 如果连续两轮优化没有提升，或者出现异常（模型加载失败、性能大幅下降、dmesg 里出现 gpu fault/hangcheck），
  回滚到最近的稳定配置，写入日志后停止，不要再重启。
- 全部完成后创建 `DONE` 文件，不要再调用重启脚本。
- 重启前备份将要改动的启动相关配置（内核参数、驱动、服务）到 `run/stable/`，并在日志里写明回滚命令。
- 无人值守时没有预先放行的命令会卡在权限提示上：卡住时先写入日志，不要绕过。
