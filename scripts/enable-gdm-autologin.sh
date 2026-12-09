#!/usr/bin/env bash
# Run as:  sudo bash ~/q8b-kuda/scripts/enable-gdm-autologin.sh
# Enables GDM automatic login for user radxa (backup: /etc/gdm3/custom.conf.bak-autologin).
# Undo:    sudo cp /etc/gdm3/custom.conf.bak-autologin /etc/gdm3/custom.conf
set -euo pipefail
F=/etc/gdm3/custom.conf
cp -n "$F" "$F.bak-autologin"
sed -i -E 's/^#?\s*AutomaticLoginEnable\s*=.*/AutomaticLoginEnable = true/; s/^#?\s*AutomaticLogin\s*=.*/AutomaticLogin = radxa/' "$F"
grep -nE '^\[daemon\]|AutomaticLogin' "$F"
echo "OK (takes effect at next boot)"
