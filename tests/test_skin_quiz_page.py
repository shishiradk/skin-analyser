"""
The skin questions on the results page, in a real browser with the page's real security policy.

Breaking the page on purpose (never sending the answers, keeping them for the next photo, never showing
the form) passed every other test. Needs `pip install playwright` and an installed Chrome or Edge;
without them it is skipped. No browser is downloaded and no model is loaded.
"""
from __future__ import annotations

import io
import threading
import time

import pytest
from PIL import Image

from tests.conftest import FakeAnalyzer, png_bytes

sync_api = pytest.importorskip("playwright.sync_api")

OILY = {"tight_after_washing": "no", "forehead_nose_shiny": "yes", "cheeks_shiny": "yes"}
DRY = {"tight_after_washing": "yes", "forehead_nose_shiny": "no", "cheeks_shiny": "no"}


@pytest.fixture
def site(make_client):
    """The app on a real port. TestClient has already started it with the fake analyser."""
    import uvicorn
    server = uvicorn.Server(uvicorn.Config(make_client().app, port=0, log_level="error", lifespan="off"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    until(lambda: server.started)
    yield f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}/scan"
    server.should_exit = True
    thread.join(5)


@pytest.fixture
def browser():
    with sync_api.sync_playwright() as p:
        for channel in ("chrome", "msedge"):
            try:
                b = p.chromium.launch(channel=channel)
            except sync_api.Error:
                continue
            yield b
            b.close()
            return
        pytest.skip("no Chrome or Edge on this computer")


def until(true, wait=lambda: time.sleep(0.05)):
    for _ in range(200):
        if true():
            return
        wait()
    raise AssertionError("waited 10 seconds for nothing")


class Page:
    def __init__(self, page, url):
        self.page, self.errors = page, []
        page.set_default_timeout(10_000)
        page.on("pageerror", lambda e: self.errors.append(str(e)))
        page.on("console", lambda m: self.errors.append(m.text) if m.type == "error" else None)
        page.goto(url)

    def choose_photo(self, name):
        self.page.set_input_files("#file", {"name": name, "mimeType": "image/png", "buffer": png_bytes(64, 80)})
        self.page.check("#consent")

    def result(self):
        self.page.wait_for_selector("#results:not(.hidden) #x-routine > *")

    def tick(self, answers):
        for question, answer in answers.items():
            self.page.click(f"input[name={question}][value={answer}]")

    def update(self):
        self.page.click("#quiz-go")
        until(lambda: self.page.is_enabled("#quiz-go"), lambda: self.page.wait_for_timeout(50))

    status = property(lambda self: self.page.inner_text("#quiz-status"))
    routine = property(lambda self: self.page.inner_text("#x-routine"))
    ticked = property(lambda self: self.page.locator("#x-quiz input:checked").count())


def sent():
    """The answers that came with the newest scan, as the server stored them."""
    from serve import store
    return max(store._jobs.values(), key=lambda j: j["created_at"])["skin_answers"]


def test_answers_change_the_routine_and_stay_with_their_photo(site, browser):
    p = Page(browser.new_page(), site)
    p.choose_photo("a.png")
    p.page.click("#go")
    p.result()
    assert p.page.locator("#x-quiz fieldset").count() == 3 and p.ticked == 0 and not sent()

    p.tick(DRY)
    p.page.focus("#quiz-go")
    p.update()
    assert "for dry skin" in p.status and "ceramides" in p.routine
    assert p.page.evaluate("document.activeElement.id") == "quiz-go"        # keyboard users keep their place

    # ticked but not applied: the page says so, and everything on it still means the applied ones
    p.tick(OILY)
    assert "Press" in p.status and "ceramides" in p.routine
    p.page.fill("#ing-text", "Aqua, Alcohol Denat")
    p.page.click("#ing-go")
    assert "dry or tight skin" in p.page.locator("#ing-out p").first.inner_text()
    p.tick(DRY)
    assert "for dry skin" in p.status

    p.tick(OILY)
    p.page.click("#again")
    p.result()
    assert sent() == OILY and "for oily skin" in p.status and p.ticked == 3

    # someone else's photo is chosen while this one is still being scanned
    FakeAnalyzer.delay = 1.0
    p.page.click("#again")
    p.page.wait_for_selector("#progress:not(.hidden)")
    p.choose_photo("b.png")
    assert p.page.is_hidden("#progress") and p.page.is_enabled("#go")
    p.page.wait_for_timeout(1500)
    assert p.page.is_hidden("#results")                                     # the first person's result
    FakeAnalyzer.delay = 0.0
    p.page.click("#go")
    p.result()
    assert not sent() and p.ticked == 0 and p.status == ""
    assert p.errors == []


def test_chosen_answer_is_visible_in_high_contrast_mode(site, browser):
    p = Page(browser.new_page(forced_colors="active"), site)
    p.choose_photo("a.png")
    p.page.click("#go")
    p.result()
    p.tick({"cheeks_shiny": "yes"})

    def fill(answer):                           # the pixels, because the page still reports its own colours
        button = p.page.locator(f"input[name=cheeks_shiny][value={answer}] + .tagbtn")
        shot = Image.open(io.BytesIO(button.screenshot())).convert("RGB")
        return shot.getpixel((shot.width // 2, 5))
    assert fill("yes") != fill("no")
