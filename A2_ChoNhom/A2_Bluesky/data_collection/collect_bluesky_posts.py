#!/usr/bin/env python3
"""Collect public Bluesky posts within two years before dataset capture time."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime, timedelta, timezone, tzinfo
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


API_URL = "https://public.api.bsky.app/xrpc/app.bsky.feed.getAuthorFeed"
# The supplied dataset has millions of follower handles in `handleSeguidor`.
# The project seed accounts are the 6,972 distinct values in `handle`.
DEFAULT_COLUMNS = ("handle",)
DEFAULT_TIME_COLUMN = "FechaHora"
USER_AGENT = "IS353-Bluesky-Posts-Research/1.0"


def normalize_handle(value: Any) -> str:
    handle = str(value or "").strip()
    return handle[1:] if handle.startswith("@") else handle


def parse_capture_time(value: Any, local_zone: tzinfo) -> datetime | None:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        parsed = value
    else:
        parsed = datetime.fromisoformat(str(value).strip().replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=local_zone)
    return parsed.astimezone(timezone.utc)


# [CAU-TRUC CT01 | THU THAP] [PROPOSAL: muc 3; Appendix 1 tuan2]
# [GIU-NGUYEN NGUON TRUOC] Day la collector da cung cap, khong phai luong train.
# [CONG-THUC C01] window=[capture_time - 2 calendar years, capture_time].
# La2nam lich (co xu ly ngay29/2), khong mac dinh2*365ngay.
# Ngay capture la moc audit, khong phai ngay tao follow. Co code loc thoi gian
# khong chung minh assets hien tai da duoc tai tao va audit cutoff day du.
def two_years_before(value: datetime) -> datetime:
    try:
        return value.replace(year=value.year - 2)
    except ValueError:  # February 29 -> February 28 in a non-leap year
        return value.replace(year=value.year - 2, day=28)


def load_actor_cutoffs(
    path: Path,
    columns: list[str],
    time_column: str,
    local_zone: tzinfo,
    cutoff_mode: str,
) -> dict[str, datetime]:
    """Use each actor's latest observed row time, or the dataset-wide latest time."""
    actor_cutoffs: dict[str, datetime] = {}
    dataset_max: datetime | None = None

    def consume(row: dict[str, Any]) -> None:
        nonlocal dataset_max
        raw_time = row.get(time_column)
        try:
            captured_at = parse_capture_time(raw_time, local_zone)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Không đọc được thời gian {raw_time!r} ở cột {time_column}.") from exc
        if captured_at is None:
            return
        if dataset_max is None or captured_at > dataset_max:
            dataset_max = captured_at
        for column in columns:
            actor = normalize_handle(row.get(column))
            if actor and (actor not in actor_cutoffs or captured_at > actor_cutoffs[actor]):
                actor_cutoffs[actor] = captured_at

    if path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames:
                raise ValueError("CSV không có dòng tiêu đề.")
            required = [*columns, time_column]
            missing = [column for column in required if column not in reader.fieldnames]
            if missing:
                raise ValueError(f"Thiếu cột {missing}; hiện có: {reader.fieldnames}")
            for row in reader:
                consume(row)
    elif path.suffix.lower() == ".avro":
        try:
            from fastavro import reader as avro_reader
        except ImportError as exc:
            raise RuntimeError(
                "Đọc Avro cần fastavro. Cài bằng: python -m pip install fastavro"
            ) from exc
        with path.open("rb") as stream:
            for row in avro_reader(stream):
                consume(row)
    else:
        raise ValueError("Đầu vào phải có định dạng .csv hoặc .avro.")

    if cutoff_mode == "dataset_max":
        if dataset_max is None:
            raise ValueError(f"Không có timestamp hợp lệ trong cột {time_column}.")
        return {actor: dataset_max for actor in actor_cutoffs}
    if not actor_cutoffs:
        raise ValueError(f"Không tìm thấy handle có timestamp hợp lệ ở cột {time_column}.")
    return actor_cutoffs


def request_page(actor: str, params: dict[str, str]) -> dict[str, Any]:
    url = f"{API_URL}?{urlencode({'actor': actor, **params})}"
    request = Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    with urlopen(request, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def parse_post_time(value: str) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def image_alts(embed: Any) -> tuple[bool, list[str]]:
    """Return whether an image embed exists and its user-provided alt text."""
    if not isinstance(embed, dict):
        return False, []
    embed_type = str(embed.get("$type", ""))
    if "recordWithMedia" in embed_type:
        return image_alts(embed.get("media"))
    images = embed.get("images")
    if not isinstance(images, list):
        return False, []
    return True, [str(item.get("alt", "")).strip() for item in images
                  if isinstance(item, dict) and str(item.get("alt", "")).strip()]


# [CAU-TRUC CT01] [CONG-THUC C02] keep=(start_at<=created_at<=captured_at)
# AND dung author AND post_uri chua thay. API co pagination/retry; khong cam ket
# co the phuc hoi bai da xoa hoac thu thap day du moi bai lich su.
# Anh/alt co the luu metadata tho; preprocessing hien tai KHONG dung chung hoc model.
def fetch_posts(
    actor: str,
    captured_at: datetime,
    delay: float,
    retries: int,
) -> tuple[list[dict[str, Any]], int]:
    """Page backward through the author's feed until the two-year lower bound."""
    start_at = two_years_before(captured_at)
    posts: list[dict[str, Any]] = []
    seen: set[str] = set()
    cursor: str | None = None
    pages_scanned = 0

    while True:
        params = {"limit": "100", "filter": "posts_no_replies"}
        if cursor:
            params["cursor"] = cursor

        payload = None
        for attempt in range(retries + 1):
            try:
                payload = request_page(actor, params)
                break
            except HTTPError as exc:
                if (exc.code == 429 or 500 <= exc.code < 600) and attempt < retries:
                    retry_after = exc.headers.get("Retry-After", "")
                    try:
                        wait_seconds = float(retry_after)
                    except ValueError:
                        wait_seconds = min(2**attempt, 30)
                    time.sleep(wait_seconds)
                    continue
                raise RuntimeError(f"HTTP {exc.code}: {exc.reason}") from exc
            except (URLError, TimeoutError, json.JSONDecodeError) as exc:
                if attempt < retries:
                    time.sleep(min(2**attempt, 30))
                    continue
                raise RuntimeError(f"Lỗi kết nối/API: {exc}") from exc
        if payload is None:
            break

        pages_scanned += 1
        feed = payload.get("feed", [])
        crossed_start = False
        for item in feed:
            post = item.get("post") or {}
            record = post.get("record") or {}
            author = post.get("author") or {}
            returned_handle = normalize_handle(author.get("handle")).lower()
            if returned_handle and returned_handle != actor.lower():
                continue  # ignore reposts by this actor of somebody else's post

            created_at = record.get("createdAt", "")
            post_time = parse_post_time(created_at)
            if post_time is None:
                continue
            if post_time < start_at:
                crossed_start = True
                continue
            if post_time > captured_at:
                continue

            uri = post.get("uri", "")
            text = record.get("text") or ""
            has_record_images, record_alts = image_alts(record.get("embed"))
            has_view_images, view_alts = image_alts(post.get("embed"))
            alts = list(dict.fromkeys(record_alts + view_alts))
            has_images = has_record_images or has_view_images
            if not text.strip() and not has_images:
                continue
            if uri and uri in seen:
                continue
            if uri:
                seen.add(uri)
            posts.append(
                {
                    "handle": actor,
                    "author_did": author.get("did", ""),
                    "post_uri": uri,
                    "cid": post.get("cid", ""),
                    "created_at": created_at,
                    "capture_time": captured_at.isoformat(),
                    "window_start": start_at.isoformat(),
                    "window_end": captured_at.isoformat(),
                    "language_tags": record.get("langs") or [],
                    "text_raw": text,
                    "has_images": has_images,
                    "image_alt_texts": alts,
                }
            )

        # getAuthorFeed is paginated newest-to-oldest. Once a page reaches older
        # than the lower bound, later pages cannot contain in-window posts.
        cursor = payload.get("cursor")
        if crossed_start or not cursor or not feed:
            break
        time.sleep(delay)

    return posts, pages_scanned


def append_status(path: Path, row: dict[str, Any]) -> None:
    fields = ["handle", "capture_time", "window_start", "window_end", "status", "posts_fetched", "pages_scanned", "error"]
    new_file = not path.exists() or path.stat().st_size == 0
    with path.open("a", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="BlueSky_dataset.csv hoặc BlueSky.avro")
    parser.add_argument("--out-dir", type=Path, default=Path("bluesky_raw_2y_authors"))
    parser.add_argument("--columns", nargs="+", default=list(DEFAULT_COLUMNS))
    parser.add_argument("--time-column", default=DEFAULT_TIME_COLUMN, help="Mặc định FechaHora")
    parser.add_argument(
        "--cutoff-mode", choices=("per-user", "dataset_max"), default="per-user",
        help="per-user dùng mốc mới nhất mỗi handle xuất hiện; dataset_max dùng mốc muộn nhất toàn file",
    )
    parser.add_argument(
        "--capture-timezone", default="Asia/Ho_Chi_Minh",
        help="Múi giờ gán cho FechaHora nếu timestamp không có múi giờ (mặc định UTC+7)",
    )
    parser.add_argument("--delay", type=float, default=0.15, help="Giây nghỉ giữa các trang/tài khoản")
    parser.add_argument("--retries", type=int, default=4)
    parser.add_argument("--no-resume", action="store_true", help="Không dùng checkpoint")
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error(f"Không tìm thấy đầu vào: {args.input}")
    if args.delay < 0:
        parser.error("--delay không được âm")
    try:
        local_zone = ZoneInfo(args.capture_timezone)
    except ZoneInfoNotFoundError:
        if args.capture_timezone == "Asia/Ho_Chi_Minh":
            # Windows Python installations may not ship the IANA tz database.
            local_zone = timezone(timedelta(hours=7))
        else:
            parser.error(f"Không tìm thấy dữ liệu múi giờ: {args.capture_timezone}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    try:
        cutoffs = load_actor_cutoffs(
            args.input, args.columns, args.time_column, local_zone, args.cutoff_mode
        )
    except (ValueError, RuntimeError) as exc:
        print(f"Lỗi đọc dataset: {exc}", file=sys.stderr)
        return 2
    handles = sorted(cutoffs)
    raw_path = args.out_dir / "posts_raw.jsonl"
    status_path = args.out_dir / "fetch_status.csv"
    checkpoint = args.out_dir / "completed_handles_2y.txt"
    completed = set()
    if not args.no_resume and checkpoint.exists():
        completed = {line.strip().lower() for line in checkpoint.read_text(encoding="utf-8").splitlines()}

    print(f"Tìm thấy {len(handles):,} tài khoản có mốc capture.")
    print(f"Mốc mode: {args.cutoff_mode}; khung thời gian: hai năm trước mỗi mốc capture.")
    for number, actor in enumerate(handles, start=1):
        if actor.lower() in completed:
            continue
        captured_at = cutoffs[actor]
        start_at = two_years_before(captured_at)
        print(f"[{number}/{len(handles)}] {actor}: {start_at.date()} đến {captured_at.date()}")
        try:
            posts, pages = fetch_posts(actor, captured_at, args.delay, args.retries)
            with raw_path.open("a", encoding="utf-8") as stream:
                for post in posts:
                    stream.write(json.dumps(post, ensure_ascii=False) + "\n")
            append_status(status_path, {
                "handle": actor,
                "capture_time": captured_at.isoformat(),
                "window_start": start_at.isoformat(),
                "window_end": captured_at.isoformat(),
                "status": "ok",
                "posts_fetched": len(posts),
                "pages_scanned": pages,
                "error": "",
            })
            with checkpoint.open("a", encoding="utf-8") as stream:
                stream.write(actor + "\n")
            completed.add(actor.lower())
        except Exception as exc:
            append_status(status_path, {
                "handle": actor,
                "capture_time": captured_at.isoformat(),
                "window_start": start_at.isoformat(),
                "window_end": captured_at.isoformat(),
                "status": "error",
                "posts_fetched": 0,
                "pages_scanned": 0,
                "error": str(exc),
            })
            print(f"  Lỗi: {exc}", file=sys.stderr)
        time.sleep(args.delay)

    print(f"Thu thập xong. Dữ liệu gốc: {raw_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
