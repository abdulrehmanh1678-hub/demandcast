"""Open the report and the dashboard in Chrome, check that they work, and optionally take the README's pictures.

pip install playwright            # uses the Chrome that is already installed
python scripts/browser_check.py --pictures docs
"""

import argparse
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import Browser, ConsoleMessage, Page, sync_playwright

from demandcast.cli import main as demandcast

ROOT = Path(__file__).resolve().parents[1]
PORT = 8599


def new_page(browser: Browser, problems: list[str], width: int = 1180, height: int = 900, **options) -> Page:
    page = browser.new_page(viewport={"width": width, "height": height}, device_scale_factor=2, **options)

    def note(message: ConsoleMessage) -> None:
        if message.type == "error":
            problems.append(message.text)

    page.on("console", note)
    page.on("pageerror", lambda error: problems.append(str(error)))
    return page


def fits(page: Page) -> bool:
    return page.evaluate("document.documentElement.scrollWidth <= innerWidth")


def check_report(browser: Browser, report: Path, pictures: Path | None) -> None:
    problems: list[str] = []
    page = new_page(browser, problems)
    page.goto(report.as_uri())
    chart = page.locator("svg").first
    box = chart.bounding_box()
    page.mouse.move(box["x"] + box["width"] * 0.9, box["y"] + box["height"] * 0.5)
    tip = page.locator(".tip")
    assert tip.is_visible()
    assert "Likely range" in tip.inner_text()
    page.mouse.move(2, 2)
    assert not tip.is_visible()
    chart.focus()
    page.keyboard.press("ArrowLeft")
    assert "Forecast" in tip.inner_text()
    page.keyboard.press("Escape")
    assert not tip.is_visible()
    page.locator("summary").first.click()
    assert page.locator("details table").first.is_visible()
    page.locator("summary").first.click()
    assert fits(page)
    if pictures:
        chart.blur()
        page.screenshot(path=pictures / "report.png")
        page.screenshot(path=pictures / "report-full.png", full_page=True)

    dark = new_page(browser, problems, color_scheme="dark")
    dark.goto(report.as_uri())
    phone = new_page(browser, problems, 390, 844)
    phone.goto(report.as_uri())
    assert fits(phone)
    if pictures:
        dark.screenshot(path=pictures / "report-dark.png")
        phone.screenshot(path=pictures / "report-phone.png")
    assert not problems, problems


def check_dashboard(browser: Browser, orders: Path, pictures: Path | None) -> None:
    script = ROOT / "src" / "demandcast" / "dashboard.py"
    command = [sys.executable, "-m", "streamlit", "run", str(script), "--server.headless=true", f"--server.port={PORT}",
               "--browser.gatherUsageStats=false"]  # fmt: skip
    server = subprocess.Popen(command)
    try:
        address = f"http://localhost:{PORT}"
        for _ in range(60):
            try:
                urllib.request.urlopen(f"{address}/_stcore/health", timeout=2)
                break
            except OSError:
                time.sleep(0.5)
        problems: list[str] = []
        page = new_page(browser, problems, 1400, 1000)
        page.goto(address)
        page.get_by_text("Usually off by").first.wait_for(timeout=120_000)
        page.locator("[data-testid=stVegaLiteChart] canvas, [data-testid=stVegaLiteChart] svg").first.wait_for()
        page.wait_for_timeout(1500)
        if pictures:
            page.screenshot(path=pictures / "dashboard.png")

        page.locator("input[type=file]").first.set_input_files(orders)
        page.get_by_text("An invented homeware shop").wait_for(state="detached", timeout=120_000)
        page.get_by_text("Usually off by").first.wait_for(timeout=120_000)
        with page.expect_download() as download:
            page.get_by_role("button", name="Download the report").click()
        assert Path(download.value.path()).read_text(encoding="utf-8").startswith("<!doctype html>")
        assert page.locator("[data-testid=stException]").count() == 0
    finally:
        server.terminate()
        server.wait()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pictures", type=Path, help="folder to put the pictures in")
    options = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder, sync_playwright() as playwright:
        shop = Path(folder)
        demandcast(["sample", folder])
        report = shop / "report.html"
        demandcast(["forecast", str(shop / "orders.csv"), "--events", str(shop / "events.csv"), "--currency", "$",
                    "--top", "4", "--report", str(report), "--title", "Homeware shop"])  # fmt: skip
        browser = playwright.chromium.launch(channel="chrome")
        check_report(browser, report, options.pictures)
        check_dashboard(browser, shop / "orders.csv", options.pictures)
        browser.close()
    print("The report and the dashboard work in Chrome.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
