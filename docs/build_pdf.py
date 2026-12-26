"""Print the tutorials and API from the Sphinx HTML build."""

import argparse
from html import escape
from pathlib import Path
import posixpath
import subprocess
import sys
from urllib.parse import unquote, urlsplit

from bs4 import BeautifulSoup
from playwright.sync_api import sync_playwright

DOCS = Path(__file__).resolve().parent
BUILD = DOCS / "_build"
HTML = BUILD / "html"


def article(path):
    source = (HTML / path).read_text(encoding="utf-8")
    # Skip long view-source listings before parsing the API pages.
    source = source.partition("<details class='source'>")[0]
    body = BeautifulSoup(source, "html.parser").select_one("article")
    for item in body.select(
        ".headerlink, .viewcode-link, .sphx-glr-footer, .sphx-glr-download-link-note,"
        " .sphx-glr-timing, .sphx-glr-thumbnails, .sphx-glr-thumbcontainer,"
        " details.source, p.size, script, button"
    ):
        item.decompose()
    for heading in body.select("h2, h3, .rubric"):
        title = heading.get_text(strip=True)
        if title == "Source" or title.startswith("Examples using"):
            heading.decompose()
    for img in body.select("img"):
        img["src"] = (
            (HTML / path).parent.joinpath(img["src"]).resolve().as_uri()
        )
        img.attrs.pop("srcset", None)
        img.attrs.pop("loading", None)
    return body


def chapter(path, body, pages):
    # Sphinx IDs (including footnotes) are unique only within a page.
    for node in body.select("[id]"):
        node["id"] = path + "-" + node["id"]
    for link in body.select("a[href]"):
        url = urlsplit(link["href"])
        if url.scheme or url.netloc:
            continue
        target = path
        if url.path:
            target = posixpath.normpath(
                posixpath.join(posixpath.dirname(path), unquote(url.path))
            )
        if target in pages:
            anchor = "-" + unquote(url.fragment) if url.fragment else ""
            link["href"] = "#" + target + anchor
        else:
            link.unwrap()
    body["id"] = path
    return str(body)


def manual():
    index = BeautifulSoup(
        (HTML / "tutorial/index.html").read_text(encoding="utf-8"),
        "html.parser",
    ).select_one("article")
    tutorials = list(
        dict.fromkeys(
            "tutorial/" + a["href"]
            for a in index.select('a[href^="plot_"][href$=".html"]')
        )
    )
    api = article("api.html")
    entries = dict.fromkeys(
        a["href"].split("#")[0] for a in api.select('a[href^="generated/"]')
    )
    if not tutorials or not entries:
        raise ValueError("Missing tutorials or API entries in the HTML build")
    pages = [*tutorials, "api.html", *entries]
    toc = ["<h1>Contents</h1><h2>Tutorials</h2>"]
    chapters = []
    for path in pages:
        body = api if path == "api.html" else article(path)
        if path in tutorials:
            title = escape(body.h1.get_text(strip=True))
            toc.append(f'<a href="#{path}">{title}</a>')
        if path == "api.html":
            toc.append('<h2><a href="#api.html">API reference</a></h2>')
            for section in api.select("section[id] > h2"):
                title = escape(section.get_text(strip=True))
                toc.append(
                    f'<a href="#api.html-{section.parent["id"]}">{title}</a>'
                )
        chapters.append(chapter(path, body, pages))
    css = (DOCS / "manual" / "print.css").read_text(encoding="utf-8")
    logo = (HTML / "_static/logo/brainplot.svg").as_uri()
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
    <title>brainplot manual</title><style>{css}</style>
    <body><header><img src="{logo}" alt="brainplot">
    <h1>EEG figures with MNE-Python</h1><p>Tutorials and API reference</p>
    <pre>python -m pip install brainplot</pre></header>
    <nav>{"".join(toc)}</nav>{"".join(chapters)}</body></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--from-html", action="store_true", help="reuse a fresh HTML build"
    )
    if not parser.parse_args().from_html:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "sphinx",
                "-W",
                "--keep-going",
                "-b",
                "html",
                "docs/manual",
                "docs/_build/html",
            ],
            cwd=DOCS.parent,
            check=True,
        )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "playwright",
            "install",
            "chromium",
            "--only-shell",
        ],
        check=True,
    )
    book = BUILD / "manual.html"
    book.write_text(manual(), encoding="utf-8")
    output = BUILD / "brainplot.pdf"
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page()
        page.goto(book.as_uri(), timeout=120000)
        missing = page.evaluate("""() => [
            ...Array.from(document.images).filter(i => !i.naturalWidth).map(i => i.src),
            ...Array.from(document.links).filter(a => a.hash && a.href.startsWith(
                location.href + '#') && !document.getElementById(
                decodeURIComponent(a.hash.slice(1)))).map(a => a.hash)
        ]""")
        if missing:
            raise ValueError(f"Missing PDF targets: {missing[:10]}")
        page.pdf(
            path=output,
            prefer_css_page_size=True,
            print_background=True,
            outline=True,
            tagged=True,
        )
        browser.close()
    print(output)


if __name__ == "__main__":
    main()
