#!/usr/bin/env python3
"""Clean a posts_raw.jsonl file and create post-level and user-level CSVs."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any


URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
MENTION_RE = re.compile(r"(?<![\w.+-])@[A-Za-z0-9][A-Za-z0-9._-]*")
HASHTAG_RE = re.compile(r"(?<!\w)#([^\W_][\w]*)", re.UNICODE)
SPACE_RE = re.compile(r"\s+")


# [CAU-TRUC CT01 | TIEN XU LY] [PROPOSAL: muc 3; Appendix 1 tuan2]
# [GIU-NGUYEN] NFKC -> boURL -> tuy chon bo mention -> hashtag -> chuan whitespace.
# Day la chuyen doi chuoi/regex, KHONG co loss/model hoc may tai ham nay.
# Khong tu dich ngon ngu, khong tu bo stopwords/stemming/emoji.
def clean_text(text: str, remove_mentions: bool, hashtag_mode: str) -> str:
    value = unicodedata.normalize("NFKC", text or "")
    value = URL_RE.sub(" ", value)
    if remove_mentions:
        value = MENTION_RE.sub(" ", value)
    if hashtag_mode == "keep_text":
        value = HASHTAG_RE.sub(r"\1", value)
    else:
        value = HASHTAG_RE.sub(" ", value)
    return SPACE_RE.sub(" ", value).strip()


# [CAU-TRUC CT01] [CONG-THUC C03] text_user=join(posts_clean_user)[:max_user_chars].
# Giu post-level created_at/text_raw/text_clean rieng; bang user-level gop text
# khong du de chung minh timestamp tung bai. Languages la loc metadata tags,
# khong phai model nhan dien/dich da ngon ngu. Khong doc anh/alt de hoc.
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="posts_raw.jsonl từ collector")
    parser.add_argument("--out-dir", type=Path, default=Path("bluesky_processed"))
    parser.add_argument("--keep-mentions", action="store_true", help="Giữ @mentions")
    parser.add_argument("--hashtag-mode", choices=("keep_text", "remove"), default="keep_text")
    parser.add_argument("--languages", nargs="*", help="Mã ngôn ngữ, ví dụ vi en th; mặc định giữ mọi ngôn ngữ")
    parser.add_argument("--max-user-chars", type=int, default=10000)
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error(f"Không tìm thấy file đầu vào: {args.input}")
    if args.max_user_chars < 1:
        parser.error("--max-user-chars phải lớn hơn 0")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    allowed = {lang.split("-")[0].lower() for lang in args.languages} if args.languages else None
    user_texts: dict[str, list[str]] = defaultdict(list)
    user_text_lengths: dict[str, int] = defaultdict(int)
    user_languages: dict[str, set[str]] = defaultdict(set)
    user_counts: dict[str, int] = defaultdict(int)
    skipped_language = 0
    malformed = 0
    post_count = 0

    post_path = args.out_dir / "posts_clean.csv"
    with args.input.open("r", encoding="utf-8") as stream, post_path.open(
        "w", encoding="utf-8-sig", newline=""
    ) as output_stream:
        writer = csv.DictWriter(
            output_stream,
            fieldnames=[
                "handle", "post_uri", "cid", "created_at", "language_tags",
                "text_raw", "text_clean",
            ],
        )
        writer.writeheader()
        for line in stream:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                malformed += 1
                continue
            langs = record.get("language_tags") or []
            if allowed is not None and langs:
                primaries = {str(lang).split("-")[0].lower() for lang in langs}
                if not primaries.intersection(allowed):
                    skipped_language += 1
                    continue
            text_raw = str(record.get("text_raw") or "")
            # This project uses post text only; image metadata and alt text are intentionally ignored.
            text_clean = clean_text(text_raw, not args.keep_mentions, args.hashtag_mode)
            if not text_clean:
                continue

            handle = str(record.get("handle") or "")
            lang_string = ",".join(str(lang) for lang in langs)
            writer.writerow({
                "handle": handle,
                "post_uri": record.get("post_uri", ""),
                "cid": record.get("cid", ""),
                "created_at": record.get("created_at", ""),
                "language_tags": lang_string,
                "text_raw": text_raw,
                "text_clean": text_clean,
            })
            post_count += 1
            if handle:
                user_counts[handle] += 1
                user_languages[handle].update(str(lang) for lang in langs)
                # Respect the cap while accumulating to keep memory predictable.
                if user_text_lengths[handle] < args.max_user_chars:
                    remaining = args.max_user_chars - user_text_lengths[handle]
                    part = text_clean[:remaining]
                    user_texts[handle].append(part)
                    user_text_lengths[handle] += len(part) + 1

    user_path = args.out_dir / "users_text.csv"
    user_rows = [
        {
            "handle": handle,
            "posts_kept": user_counts[handle],
            "language_tags": ",".join(sorted(user_languages[handle])),
            "combined_text": "\n".join(user_texts[handle])[: args.max_user_chars],
        }
        for handle in sorted(user_counts)
    ]
    with user_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["handle", "posts_kept", "language_tags", "combined_text"])
        writer.writeheader()
        writer.writerows(user_rows)

    print(f"Posts kept: {post_count:,}; accounts with text: {len(user_rows):,}.")
    print(f"Malformed JSON lines skipped: {malformed:,}; posts filtered by language: {skipped_language:,}.")
    print(f"Outputs: {post_path.resolve()} and {user_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
