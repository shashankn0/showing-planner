"""STUB, deliberately not implemented: a RESO Web API / IDX feed needs a data license

Refuses to run rather than guess endpoints or credentials
"""

from __future__ import annotations

from collections.abc import Iterator

from sources.base import ListingSource, RawListing

NOT_LICENSED_MESSAGE = (
    "Live MLS feed access is not set up. It needs a data license approved by your broker and "
    "your MLS (for FMLS, via the FMLS Marketplace). Until then, import a CSV export or add "
    "listings by address."
)


class ResoWebApiSource(ListingSource):
    name = "reso"

    def __init__(self, base_url: str | None = None, access_token: str | None = None) -> None:
        # No defaults on purpose: endpoints and tokens come only from your approved license
        self.base_url = base_url
        self.access_token = access_token

    def fetch(self) -> Iterator[RawListing]:
        raise NotImplementedError(NOT_LICENSED_MESSAGE)
