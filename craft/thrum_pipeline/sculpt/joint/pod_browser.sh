#!/bin/bash
# Stands on the rented machine where the tools look for the Mac's browser (pod_page.sh puts it there), and starts the machine's own one with its
# graphics card, through Vulkan in place of Metal. Without --enable-features=Vulkan: with it the browser drops every page off the card in its first seconds.
real=$(ls -d "$HOME"/.cache/ms-playwright/chromium-*/chrome-linux*/chrome | tail -1)
a=(${PAGE_PORT:+"--host-resolver-rules=MAP 127.0.0.1:5173 127.0.0.1:$PAGE_PORT"}) # pod_draw.sh gives every command its own copy of the page
for x in "$@"; do
  case "$x" in --use-angle=metal) x=--use-angle=vulkan ;; --headless) x=--headless=new ;; esac
  a+=("$x")
done
exec "$real" --no-sandbox --use-gl=angle "${a[@]}"
