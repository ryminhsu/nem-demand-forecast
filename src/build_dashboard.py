"""Inline the data and map into the dashboard template and write docs/index.html."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
tpl = (ROOT / "web/dashboard.html").read_text()
data = (ROOT / "web/data.js").read_text()
geo = "window.AUS_GEO = " + (ROOT / "web/australia.geojson").read_text() + ";"
live = ROOT / "docs/live.json"
data += "\nwindow.LIVE = " + (live.read_text() if live.exists() else "null") + ";"
body = tpl.replace("/*DATA*/", data).replace("/*GEO*/", geo)

head_end = body.index("</style>") + len("</style>")
page = ("<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1, viewport-fit=cover\">\n"
        + body[:head_end] + "\n</head>\n<body>\n" + body[head_end:] + "\n</body>\n</html>\n")
(ROOT / "docs").mkdir(exist_ok=True)
(ROOT / "docs/index.html").write_text(page)
print("docs/index.html", len(page) // 1024, "KB")
