"""A static route preview. Only the background requests tiles, never the stop labels."""

import math
from urllib.parse import quote

MAP_CREDIT = (
    '<small class="map-credit"><a href="https://www.openstreetmap.org/copyright" target="_blank">'
    "&copy; OpenStreetMap contributors</a></small>"
)


def _project(lat, lon):
    # Web Mercator coordinates in a one-tile world, before zoom.
    lat = max(-85.0511, min(lat, 85.0511))
    return (lon + 180) / 360, (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2


def route_map(points):
    """Fit the round trip in a square, leaving extra streets behind the itinerary."""
    world = [_project(*point) for point in points]
    xs, ys = zip(*world, strict=True)
    span = max(max(xs) - min(xs), max(ys) - min(ys), 0.00004)
    scale = 504 / span
    zoom = min(18, math.ceil(math.log2(scale / 256)))
    tile = scale / 2**zoom
    left = (min(xs) + max(xs)) / 2 * scale - 320
    top = (min(ys) + max(ys)) / 2 * scale - 320
    tiles = []
    for x in range(math.floor((left - 420) / tile), math.ceil((left + 840) / tile)):
        for y in range(math.floor((top - 160) / tile), math.ceil((top + 800) / tile)):
            url = f"https://tile.openstreetmap.org/{zoom}/{x % 2**zoom}/{y}.png"
            tiles.append(
                f'<span style="left:{(x * tile - left) / 6.4}%;top:{(y * tile - top) / 6.4}%;'
                f'width:{tile / 6.4}%;background-image:url({url})"></span>'
            )

    stops = [(x * scale - left, y * scale - top) for x, y in world]
    line = " ".join(f"{x},{y}" for x, y in stops)
    markers = []
    for n, (x, y) in enumerate(stops[:-1]):
        u, v = stops[n + 1]
        if math.hypot(u - x, v - y) > 70:
            angle = math.degrees(math.atan2(v - y, u - x))
            markers.append(
                f'<path transform="translate({(x + u) / 2} {(y + v) / 2}) rotate({angle})" '
                'd="M-5 -6 3 0 -5 6" fill="none" stroke="#acffeb" stroke-width="3"/>'
            )
        pin = (
            f'<circle r="17" fill="#7df5d6"/><text y="6" text-anchor="middle" '
            f'font-size="18" font-weight="650" fill="#062820">{n}</text>'
            if n
            else '<circle r="17" fill="#ffd090"/>'
            '<path fill="#452907" d="M-8 7V-2L0-9 8-2V7H2V1H-2V7Z"/>'
        )
        markers.append(
            f'<g transform="translate({x} {y})"><circle r="20" fill="#092720"/>{pin}</g>'
        )

    overlay = f"""
      <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 640" font-family="Segoe UI,sans-serif">
        <style>@media(max-width:440px) {{g > * {{transform: scale(1.35)}}}}</style>
        <polyline points="{line}" fill="none" stroke="#48edc2" stroke-width="4"/>
        {"".join(markers)}
      </svg>"""
    return f"""
    <div class="route-map">
      <div class="atlas">
        <div class="streets">{"".join(tiles)}</div>
        <img src="data:image/svg+xml,{quote(overlay)}"
             alt="Round trip with {len(stops) - 2} homes. The itinerary lists each numbered stop in order.">
      </div>
    </div>"""
