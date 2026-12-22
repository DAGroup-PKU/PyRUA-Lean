"""Shared model options for Coder play, batch evaluation and service checks."""

from __future__ import annotations

import argparse
import os
from urllib.parse import urlsplit

HOSTED = "https://pyrua-coder-api.pku-dagroup.com/v1"
MODEL = "PyRUA-Coder-1.0"
HOSTED_KEY = "PYRUA_CODER_API_KEY"


def add_arguments(parser: argparse.ArgumentParser, *, multiple: bool = False) -> None:
    help_text = "API root including /v1" + (" (comma-separated for replicas)" if multiple else "")
    group = parser.add_argument_group("model service")
    group.add_argument("--base-url", default=HOSTED, help=f"{help_text}, default {HOSTED}")
    group.add_argument("--model", default=MODEL, help=f"served model name, default {MODEL}")
    group.add_argument(
        "--api-key-env", help=f"key variable, default {HOSTED_KEY} for the team API only"
    )
    group.add_argument(
        "--wire-format",
        choices=("auto", "openai", "coder"),
        default="auto",
        help="auto uses the Coder template on the team API and Chat Completions elsewhere",
    )


def resolve(
    parser: argparse.ArgumentParser, args: argparse.Namespace, *, multiple: bool = False
) -> list[str]:
    """Validate before boot. A custom URL never implicitly receives a credential."""
    urls = [url.strip().rstrip("/") for url in args.base_url.split(",")]
    if len(urls) > 1 and not multiple:
        parser.error("supply one --base-url")
    for url in urls:
        try:
            parts = urlsplit(url)
            if (
                parts.scheme not in ("http", "https")
                or not parts.hostname
                or parts.username is not None
                or parts.query
                or parts.fragment
                or parts.port == 0
            ):
                raise ValueError
        except ValueError:
            parser.error("use an HTTP(S) API root without credentials, query or fragment")
        if url.endswith("/chat/completions"):
            parser.error("use the API root without /chat/completions")
    if HOSTED in urls and not all(url == HOSTED for url in urls):
        parser.error("run team and custom endpoints separately")
    hosted = urls[0] == HOSTED
    if not args.model.strip():
        parser.error("supply a nonempty --model")
    if args.wire_format == "auto":
        args.wire_format = "coder" if hosted else "openai"
    if hosted and not args.api_key_env:
        args.api_key_env = HOSTED_KEY
    if args.api_key_env and not os.environ.get(args.api_key_env):
        parser.error(f"missing environment variable {args.api_key_env}")
    args.base_url = ",".join(urls)
    return urls
