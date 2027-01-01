#!/bin/bash
# Runs on the rented machine (pod.py page): what the page and its tools need to be drawn there by the graphics card, at the same address and
# with the same command lines as on the Mac. Tools look for the Mac's browser in ~/Library/Caches/ms-playwright: there they find pod_browser.sh.
# Can be run again at any time, also while others draw: what is there already stays.
#   pod_page.sh <version of Playwright> <where craft/ lies on the Mac>
set -eo pipefail
export DEBIAN_FRONTEND=noninteractive
here=$(cd "$(dirname "$0")" && pwd); cd "$here/../../.."
exec 9> "$HOME/page.lock"; flock 9 # two studies may ask at once
if ! command -v node > /dev/null || [ "$(node -p 'process.versions.node.split(".")[0]')" != 24 ]; then
  curl -fsSL https://nodejs.org/dist/v24.16.0/node-v24.16.0-linux-x64.tar.xz -o /tmp/node.tar.xz
  tar -xJf /tmp/node.tar.xz -C /usr/local --strip-components=1 --exclude='*.md' --exclude=LICENSE
fi
if ! dpkg -s ffmpeg libegl1 libgl1 libglx0 libgles2 libgbm1 > /dev/null 2>&1; then
  apt-get update -qq; apt-get install -y -qq ffmpeg libegl1 libgl1 libglx0 libgles2 libgbm1 > /dev/null # without libEGL the card's own Vulkan does not start
fi
python -m pip install -q --break-system-packages "playwright==$1" 2>&1 | tail -1
python -m playwright install --with-deps chromium > /tmp/browser.log 2>&1 || { tail -5 /tmp/browser.log; exit 1; }
cmp -s package-lock.json node_modules/.made-from || { flock "$PWD.lock" npm ci --ignore-scripts --no-fund --no-audit 2>&1 | tail -1; cp package-lock.json node_modules/.made-from; }
n=$(ls -d "$HOME"/.cache/ms-playwright/chromium-* | tail -1 | sed 's/.*chromium-//')
for f in "chromium-$n/chrome-mac-arm64/Chrome.app/Contents/MacOS/Chrome" "chromium_headless_shell-$n/chrome-headless-shell-mac-arm64/chrome-headless-shell"; do
  install -D -m 755 "$here/pod_browser.sh" "$HOME/Library/Caches/ms-playwright/$f"
done
mkdir -p "$(dirname "$2")" && ln -sfn "$PWD" "$2" # tools that name files by their whole path find them too
echo "browser $n, node $(node --version)"
