#!/usr/bin/env bash
# Your own weekly issue, written by Claude through your Claude plan. Results stay in mine/, which git ignores.
#   bash my-week.sh             build the latest week and open it. Add --force to build it again
#   bash my-week.sh install     do that every Monday at 8:00 (macOS). A Mac that was asleep does it on waking
#   bash my-week.sh uninstall   stop doing that
set -euo pipefail
cd "$(dirname "$0")"
name="residual.my-week"
plist="$HOME/Library/LaunchAgents/$name.plist"

case "${1:-}" in
install)
  [ "$(uname)" = Darwin ] || { echo "This needs macOS. Elsewhere, add to crontab:  0 8 * * 1 bash \"$PWD/my-week.sh\""; exit 1; }
  claude=$(command -v claude) || { echo "Install Claude Code first: https://claude.com/claude-code"; exit 1; }
  mkdir -p mine "$HOME/Library/LaunchAgents"
  rm -f "$plist"
  /usr/bin/plutil -create xml1 "$plist"
  /usr/bin/plutil -insert Label -string "$name" "$plist"
  /usr/bin/plutil -insert ProgramArguments -json '[]' "$plist"
  /usr/bin/plutil -insert ProgramArguments.0 -string /bin/bash "$plist"
  /usr/bin/plutil -insert ProgramArguments.1 -string "$PWD/my-week.sh" "$plist"
  /usr/bin/plutil -insert StartCalendarInterval -json '{"Weekday":1,"Hour":8,"Minute":0}' "$plist"
  /usr/bin/plutil -insert EnvironmentVariables -json '{}' "$plist"
  /usr/bin/plutil -insert EnvironmentVariables.PATH -string "$(dirname "$claude"):$(dirname "$(command -v uv || echo /usr/bin/uv)"):/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin" "$plist"
  /usr/bin/plutil -insert StandardOutPath -string "$PWD/mine/log.txt" "$plist"
  /usr/bin/plutil -insert StandardErrorPath -string "$PWD/mine/log.txt" "$plist"
  launchctl bootout "gui/$(id -u)/$name" 2>/dev/null || true
  launchctl bootstrap "gui/$(id -u)" "$plist"
  echo "Installed. Every Monday at 8:00 the new issue opens in your browser. The log is mine/log.txt."
  exit ;;
uninstall)
  launchctl bootout "gui/$(id -u)/$name" 2>/dev/null || true
  rm -f "$plist"
  echo "Removed. Your issues are still in mine/."
  exit ;;
esac

if ! command -v claude >/dev/null 2>&1; then echo "Install Claude Code first: https://claude.com/claude-code"; exit 1; fi
if ! .venv/bin/python -c "" >/dev/null 2>&1; then
  rm -rf .venv
  if command -v uv >/dev/null 2>&1; then uv venv -q --python 3.12 .venv; else python3 -m venv .venv; fi
fi
if command -v uv >/dev/null 2>&1; then uv pip install -q --python .venv/bin/python -r requirements.lock
else .venv/bin/python -m pip install -q -r requirements.lock; fi

export RESIDUAL_ISSUES="$PWD/mine/issues" RESIDUAL_TRACE="$PWD/mine/trace"
.venv/bin/python -W ignore -m residual -v build --writer claude "$@"
.venv/bin/python -W ignore -m residual site --out mine/site
for folder in mine/site/????-??-??; do newest=${folder##*/}; done
page="$PWD/mine/site/$newest/index.html"
echo "Your issue: $page"
if [ -z "${RESIDUAL_NO_OPEN:-}" ] && command -v open >/dev/null 2>&1; then open "$page"; fi
