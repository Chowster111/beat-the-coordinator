"""Opens the live and replay pages in Chrome, on a desktop and a phone size, and runs plays."""

import json
import subprocess
import sys
import time
import urllib.error
import urllib.request

from playwright.sync_api import sync_playwright

PORT, STATIC = 8791, 8792
servers = [
    subprocess.Popen(
        [sys.executable, "-m", "coordinator", "replay", "401873155", "--speed", "3"]
        + ["--port", str(PORT)]
    ),
    subprocess.Popen(
        [sys.executable, "-m", "http.server", str(STATIC), "-d", "coordinator/web"],
        stderr=subprocess.DEVNULL,
    ),
]
base = f"http://127.0.0.1:{PORT}"


def refused(path: str, code: int, **headers) -> None:
    request = urllib.request.Request(
        base + path, b"{}" if headers.pop("post", 0) else None, headers
    )
    try:
        urllib.request.urlopen(request)
    except urllib.error.HTTPError as error:
        assert error.code == code, (path, error.code)
    else:
        raise AssertionError(f"{path} was allowed")


try:
    for _ in range(80):
        try:
            state = json.load(urllib.request.urlopen(base + "/state"))
            if state.get("now") and len(state["log"]) > 1:
                break
        except OSError:
            pass
        time.sleep(0.25)
    refused("/state", 403, Host="example.com")
    refused("/say", 415, post=1, **{"Content-Type": "text/plain"})
    refused("/../game.py", 404)
    print("pages: other hosts, content types and paths are refused")

    with sync_playwright() as play:
        browser = play.chromium.launch(
            executable_path="/usr/bin/google-chrome",
            args=["--no-sandbox", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
        )
        for name, url in (
            ("live", base + "/"),
            ("replay", f"http://127.0.0.1:{STATIC}/replay.html"),
        ):
            for width, height in ((1280, 900), (390, 800)):
                problems = []
                page = browser.new_page(viewport=dict(width=width, height=height))
                page.route("**/fonts.g*/**", lambda route: route.abort())
                page.on("pageerror", lambda error: problems.append(str(error)))
                page.goto(url)
                page.wait_for_function("document.querySelectorAll('#opts button').length > 2")
                page.click("#cams button[data-v=low]")
                page.click("#go")
                # The live replay moves on by itself, so read the words the moment they are there.
                bad = page.wait_for_function(
                    "(document.querySelector('#bad').innerText.match(/.*(incomplete|fumbled).*/) || [])[0]"
                ).json_value()
                page.wait_for_timeout(1000)
                page.locator("#fld").screenshot(path=f"data/page_{name}_{width}.png")
                wide = page.evaluate("document.documentElement.scrollWidth - innerWidth")
                assert wide <= 0 and not problems, (wide, problems)
                page.close()
                print(f"pages: {name} at {width} pixels works. {bad}")
        browser.close()
finally:
    for server in servers:
        server.terminate()
