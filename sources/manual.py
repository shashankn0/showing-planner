"""Add listings by typing or pasting addresses"""

from __future__ import annotations

from collections.abc import Iterable, Iterator

from core.config import UserPrefs
from sources.addresses import is_plausible_street, normalize_state, parse_full_address
from sources.base import ListingSource, RawListing


class ManualEntrySource(ListingSource):
    """Build listings from free-text addresses, one per line"""

    name = "manual"

    def __init__(self, addresses: Iterable[str] = (), prefs: UserPrefs | None = None) -> None:
        self.addresses = list(addresses)
        self.prefs = prefs or UserPrefs()
        self.skipped: list[str] = []

    @classmethod
    def from_text(cls, text: str, prefs: UserPrefs | None = None) -> ManualEntrySource:
        return cls(addresses=[ln for ln in text.splitlines() if ln.strip()], prefs=prefs)

    def fetch(self) -> Iterator[RawListing]:
        self.skipped = []
        for line in self.addresses:
            parsed = parse_full_address(line)
            if not is_plausible_street(
                parsed.street, parsed.city, parsed.state, parsed.postal_code
            ):
                self.skipped.append(line)
                continue
            yield RawListing(
                source=self.name,
                street=parsed.street or "",
                unit=parsed.unit,
                city=parsed.city or self.prefs.default_city or None,
                state=parsed.state or normalize_state(self.prefs.default_state),
                postal_code=parsed.postal_code,
            )
