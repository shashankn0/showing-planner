"""Photo-scoring actions for the UI

Separate from app.services so the core app imports without the optional vision packages
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import numpy as np
from sqlalchemy import select

from core.config import Settings
from core.db import session_scope
from core.models import Label, Listing, ListingScore, Photo, PhotoScore
from sources.photos import resolve_photo_path
from vision import registry
from vision.active import (
    COLD_START_LABELS,
    HOLDOUT_EVERY,
    interleave_holdout,
    pick_diverse,
    pick_informative,
)
from vision.config import (
    FLAGS,
    REASON_AUTO_PREFIX,
    REASON_KEEP,
    REASON_MANUAL,
    ROOMS,
    RUBRIC_VERSION,
    VisionConfig,
    is_holdout_listing,
)
from vision.embedders import EmbeddingStore, VisionUnavailable, deps_available, embed_missing
from vision.pipeline import refresh_rollups
from vision.runtime import Runtime, required_backbone
from vision.train import collect_labeled, train_and_evaluate


def vision_ready() -> bool:
    """True when the optional packages for CLIP-based scoring are installed"""
    d = deps_available()
    return d["torch"] and d["open_clip"] and d["scikit-learn"]


def active_model_version(settings: Settings) -> str | None:
    return registry.active_version(settings.models_dir)


@dataclass
class ReviewPhoto:
    photo: Photo
    room: str | None = None
    room_conf: float | None = None
    condition: float | None = None
    condition_conf: float | None = None
    flags: dict[str, float] = field(default_factory=dict)
    quality_note: str | None = None


@dataclass
class ListingReview:
    listing: Listing
    version: str | None
    overall: float | None
    worst_room: str | None
    worst_room_score: float | None
    by_room: dict
    limited_coverage: bool
    missing_core_rooms: list[str]
    photos: list[ReviewPhoto]


def _score_version(settings: Settings, session, listing_id: int) -> str | None:
    """Prefer the active model's scores, else the most recent"""
    active = active_model_version(settings)
    q = select(ListingScore).where(ListingScore.listing_id == listing_id)
    rows = list(session.scalars(q.order_by(ListingScore.created_at)))
    if not rows:
        return None
    for r in rows:
        if active and r.model_version == active:
            return active
    return rows[-1].model_version


def review_listing(settings: Settings, listing_id: int) -> ListingReview | None:
    with session_scope(settings) as s:
        listing = s.get(Listing, listing_id)
        if listing is None:
            return None
        version = _score_version(settings, s, listing_id)
        ls = (
            s.scalar(
                select(ListingScore).where(
                    ListingScore.listing_id == listing_id, ListingScore.model_version == version
                )
            )
            if version
            else None
        )
        photos = list(listing.photos)
        scores = (
            {
                sc.photo_id: sc
                for sc in s.scalars(
                    select(PhotoScore).where(
                        PhotoScore.photo_id.in_([p.id for p in photos] or [0]),
                        PhotoScore.model_version == version,
                    )
                )
            }
            if version
            else {}
        )
        items = []
        for p in photos:
            sc = scores.get(p.id)
            flags = (
                {k: v for k, v in (sc.flags or {}).items() if not k.startswith("_")} if sc else {}
            )
            items.append(
                ReviewPhoto(
                    photo=p,
                    room=sc.room_type if sc else None,
                    room_conf=sc.room_type_conf if sc else None,
                    condition=sc.condition_score if sc else None,
                    condition_conf=sc.condition_conf if sc else None,
                    flags=flags,
                    quality_note=(sc.flags or {}).get("_quality") if sc else None,
                )
            )
        by_room = (ls.by_room or {}) if ls else {}
        return ListingReview(
            listing=listing,
            version=version,
            overall=ls.overall if ls else None,
            worst_room=ls.worst_room if ls else None,
            worst_room_score=ls.worst_room_score if ls else None,
            by_room=by_room.get("rooms", {}),
            limited_coverage=bool(by_room.get("limited_coverage")),
            missing_core_rooms=list(by_room.get("missing_core_rooms", [])),
            photos=items,
        )


def set_photo_excluded(settings: Settings, photo_id: int, excluded: bool) -> None:
    """User decision from the review grid. Overrides automatic exclusion either way"""
    with session_scope(settings) as s:
        p = s.get(Photo, photo_id)
        if p is None:
            return
        was_auto = (p.exclude_reason or "").startswith(REASON_AUTO_PREFIX)
        if excluded:
            p.excluded, p.exclude_reason = True, REASON_MANUAL
        else:
            p.excluded, p.exclude_reason = False, REASON_KEEP if was_auto else None
        listing_id = p.listing_id
        version = active_model_version(settings) or _score_version(settings, s, listing_id)
    if version:
        refresh_rollups(settings, version, [listing_id])


@dataclass
class LabelStats:
    labeled: int  # Photos with a condition label
    unsure: int
    holdout_labeled: int
    available: int  # Unlabeled, non-excluded photos
    embedded: int  # Of those, ones with a cached embedding


def _store(settings: Settings, cfg: VisionConfig | None = None) -> EmbeddingStore:
    return EmbeddingStore(settings.embeddings_dir, required_backbone(settings, cfg))


def label_stats(settings: Settings) -> LabelStats:
    cfg = VisionConfig.load()
    store = _store(settings, cfg)
    with session_scope(settings) as s:
        latest: dict[int, Label] = {}
        for lab in s.scalars(select(Label).order_by(Label.id)):
            latest[lab.photo_id] = lab
        scored = {pid: lab for pid, lab in latest.items() if not lab.unsure and lab.condition}
        home = dict(s.execute(select(Photo.id, Photo.listing_id)).all())
        free = [
            p
            for p in s.scalars(select(Photo).where(Photo.excluded.is_(False)))
            if p.id not in latest
        ]
        return LabelStats(
            labeled=len(scored),
            unsure=sum(1 for lab in latest.values() if lab.unsure),
            holdout_labeled=sum(
                is_holdout_listing(home[pid], cfg.holdout_fraction_denominator)
                for pid in scored
                if pid in home
            ),
            available=len(free),
            embedded=sum(store.get(p.sha256) is not None for p in free),
        )


def prepare_embeddings(settings: Settings, runtime: Runtime, progress=None) -> int:
    """Read every usable photo once so it can be ordered for labeling. Returns photos embedded"""
    with session_scope(settings) as s:
        items = [
            (p.sha256, resolve_photo_path(settings, p.path))
            for p in s.scalars(select(Photo).where(Photo.excluded.is_(False)))
        ]
    vecs, _ = embed_missing(runtime.store, runtime.embedder, items, runtime.cfg, progress)
    return len(vecs)


@dataclass
class QueueItem:
    photo_id: int
    strategy: str  # Shown to the user


class _NoEmbedder:
    """Stand-in when only cached embeddings may be read (never loads a model)"""

    id = "cache-only"
    supports_text = False

    def embed_images(self, images):
        raise VisionUnavailable("Photos need to be prepared first.")

    def embed_texts(self, texts):
        raise VisionUnavailable("not available")


def labeling_queue(
    settings: Settings,
    k: int = 20,
    seed: int | None = None,
) -> list[QueueItem]:
    """The next photos to label: diverse, then most informative, with holdout checks mixed in

    Uses cached embeddings only, so opening the labeling page never loads a model
    """
    cfg = VisionConfig.load()
    store = _store(settings, cfg)
    rng = random.Random(seed)
    with session_scope(settings) as s:
        labeled_ids = set(s.scalars(select(Label.photo_id)))
        photos = [
            p
            for p in s.scalars(select(Photo).where(Photo.excluded.is_(False)).order_by(Photo.id))
            if p.id not in labeled_ids
        ]
        known_rooms = {
            sc.photo_id: sc.room_type
            for sc in s.scalars(select(PhotoScore).order_by(PhotoScore.id))
            if sc.room_type
        }
    if not photos:
        return []
    hold_ids = {
        p.id for p in photos if is_holdout_listing(p.listing_id, cfg.holdout_fraction_denominator)
    }
    holdout = [p for p in photos if p.id in hold_ids]
    train = [p for p in photos if p.id not in hold_ids]
    n_hold = max(1, k // HOLDOUT_EVERY) if holdout else 0
    hold_pick = rng.sample(holdout, min(n_hold, len(holdout)))

    have = [(p, store.get(p.sha256)) for p in train]
    have = [(p, v) for p, v in have if v is not None]
    if not have:  # Nothing prepared yet: random order
        order = rng.sample(train, min(k, len(train)))
        strategy = "Random order (photos not prepared yet)"
        train_items = [(p.id, strategy) for p in order]
    else:
        tp = [p for p, _ in have]
        tX = np.stack([v for _, v in have])
        rooms = [known_rooms.get(p.id, "other") for p in tp]
        n_lab = label_stats(settings).labeled
        idx, strategy = None, "Diverse sample"
        if n_lab >= COLD_START_LABELS:
            try:
                with session_scope(settings) as s:
                    ls = collect_labeled(settings, s, store, _NoEmbedder(), cfg)
                ok = ls.scored
                if ok.sum() >= 20:
                    idx = pick_informative(
                        tX, rooms, ls.X[ok],
                        [r for r, keep in zip(ls.rooms, ok, strict=True) if keep], ls.y[ok], k,
                        seed=seed or 0,
                    )  # fmt: skip
                    strategy = "Most informative"
            except VisionUnavailable:
                idx = None
        if idx is None:
            idx = pick_diverse(tX, rooms, k, seed=seed or 0)
        train_items = [(tp[i].id, strategy) for i in idx]

    seen: set[int] = set()
    queue: list[QueueItem] = []
    for kind, i in interleave_holdout(list(range(len(train_items))), list(range(len(hold_pick)))):
        pid, strat = (
            train_items[i] if kind == "train" else (hold_pick[i].id, "Random check (holdout)")
        )
        if pid not in seen:
            seen.add(pid)
            queue.append(QueueItem(pid, strat))
    return queue


def save_label(
    settings: Settings,
    photo_id: int,
    *,
    condition: int | None,
    room: str,
    flags: list[str],
    unsure: bool = False,
    ms_spent: int | None = None,
) -> int:
    if not unsure and condition not in (1, 2, 3, 4, 5):
        raise ValueError("Condition must be 1 to 5.")
    if room not in ROOMS:
        raise ValueError("Pick a room type.")
    cfg = VisionConfig.load()
    with session_scope(settings) as s:
        photo = s.get(Photo, photo_id)
        if photo is None:
            raise ValueError("That photo no longer exists.")
        lab = Label(
            photo_id=photo_id,
            condition=None if unsure else int(condition),
            room_type=room,
            flags=[f for f in flags if f in FLAGS],
            unsure=unsure,
            rubric_version=RUBRIC_VERSION,
            is_holdout=is_holdout_listing(photo.listing_id, cfg.holdout_fraction_denominator),
            ms_spent=ms_spent,
        )
        s.add(lab)
        s.flush()
        return lab.id


def undo_last_label(settings: Settings) -> int | None:
    """Delete the most recent label. Returns the photo id so it can be shown again"""
    with session_scope(settings) as s:
        lab = s.scalar(select(Label).order_by(Label.id.desc()).limit(1))
        if lab is None:
            return None
        pid = lab.photo_id
        s.delete(lab)
        return pid


def exclude_photo(settings: Settings, photo_id: int) -> None:
    with session_scope(settings) as s:
        p = s.get(Photo, photo_id)
        if p is not None:
            p.excluded, p.exclude_reason = True, REASON_MANUAL


def zero_shot_guess(runtime: Runtime | None, settings: Settings, photo_id: int) -> dict | None:
    """What the baseline thinks of one photo (shown only if the user asks)"""
    if runtime is None or runtime.zeroshot is None:
        return None
    with session_scope(settings) as s:
        p = s.get(Photo, photo_id)
        sha = p.sha256 if p else None
    vec = runtime.store.get(sha) if sha else None
    if vec is None:
        return None
    out = runtime.zeroshot.predict(vec[None, :])[0]
    return {"room": out.room, "condition": out.condition, "flags": out.flags}


def train_model(settings: Settings, runtime: Runtime, progress=None) -> tuple[str, dict]:
    """Train from labels and save (not activate). Raises TrainingError with a helpful message"""
    with session_scope(settings) as s:
        bundle, metrics, card = train_and_evaluate(
            settings, s, runtime.embedder, runtime.cfg, runtime.zeroshot, progress
        )
    registry.save_version(settings.models_dir, bundle, metrics, card)
    return bundle.version, metrics


def activate_model(settings: Settings, version: str | None) -> None:
    registry.set_active(settings.models_dir, version)


def model_versions(settings: Settings) -> list[dict]:
    return registry.list_versions(settings.models_dir)


def model_card(settings: Settings, version: str) -> str:
    path = settings.models_dir / version / "model_card.md"
    return path.read_text(encoding="utf-8") if path.exists() else ""
