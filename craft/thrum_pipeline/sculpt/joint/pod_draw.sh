#!/bin/bash
# Runs a command that draws pages with this machine's graphics card:  bash pod_draw.sh <command and its words>
#
# It gets its own copy of the page as it is now, with its own server, and the browser finds that copy at the usual address.
# With one server for all, files that somebody sends reload every open page in the middle of its picture, and vite goes on
# answering "not there" for files that were replaced under it. PAGE_FROM names another folder with a web/ to draw from.
# Then it waits for room on the card. A page takes up to 3.7 GB; one that finds none is thrown off the card and comes back
# without what it had drawn there once, such as the room's light.
set -u
craft=$(cd "$(dirname "$0")/../../.." && pwd); from=${PAGE_FROM:-$craft}; server=
[ -d "$from/node_modules" ] && [ -d "$HOME/Library/Caches/ms-playwright" ] || { echo "This machine cannot draw the page yet. Once: python -m thrum_pipeline.sculpt.joint.pod page <id>"; exit 1; }
mkdir -p "$HOME/pages" /tmp/card
for old in "$HOME"/pages/*; do case "${old##*/}" in *[!0-9]*) ;; *) [ -d "/proc/${old##*/}" ] || rm -rf "$old" ;; esac; done # left by a run that was shot; each is named after its process
here=$HOME/pages/$$; rm -rf "$here"; mkdir -p "$here/web"
trap 'kill $server 2>/dev/null; rm -rf "$here" /tmp/card/$$' EXIT
( flock -s 7 # not while pod.py unpacks files somebody sent
  cp "$from"/package*.json "$here/"; cp -al "$from/node_modules" "$here/"; rm -rf "$here/node_modules/.vite"
  for f in "$from"/web/*; do case "$f" in */public) cp -al "$f" "$here/web/" ;; *) cp -r "$f" "$here/web/" ;; esac; done # what is big and only replaced, never written into, is linked
) 7> "$craft.lock"
for try in 1 2 3; do
  export PAGE_PORT=$(python3 -c 'import socket;s=socket.socket();s.bind(("127.0.0.1",0));print(s.getsockname()[1])')
  (cd "$here" && exec node node_modules/vite/bin/vite.js web --host 127.0.0.1 --port $PAGE_PORT --strictPort) > "$here/vite.log" 2>&1 & server=$!
  for i in $(seq 100); do curl -sf -o /dev/null "http://127.0.0.1:$PAGE_PORT/lab/playground.html" && break 2; kill -0 $server 2>/dev/null || break; sleep .1; done
  kill $server 2>/dev/null; [ $try = 3 ] && { echo "The server of the page did not start:"; cat "$here/vite.log"; exit 1; }
done
# Who started in the last 25 seconds may not have taken all of its room yet.
exec 8> /tmp/card/turn; flock 8; since=$SECONDS
until free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); [ $((free - 3700 * $(find /tmp/card -type f -name '[0-9]*' -newermt '-25 seconds' | wc -l))) -ge 4500 ]; do
  sleep 1; [ $(((SECONDS - since) % 60)) = 59 ] && echo "waiting for room on the card: $free MB free, a page needs 4500" >&2 && sleep 1
done
touch /tmp/card/$$; exec 8>&-
"$@"
