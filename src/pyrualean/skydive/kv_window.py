# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Prefix-cache-preserving sliding vision window (hysteresis epoch compaction).

Directly implements the core KV-cache principle from the Skydive analysis:
- **Within an epoch (append-only)**: NEVER mutate earlier messages, so SGLang's
  RadixAttention / Mamba-GDN prefix cache achieves near-100% KV reuse across turns.
- **At high-water mark (hysteresis compaction)**: Once total vision images exceed
  ``hi_images`` (or prompt tokens exceed ``max_prompt_tokens``), keep Turn 0 (the
  pinned prompt + card images, preserving its ~7.6K-token prefix KV hit!) and demote
  older intermediate observation images into lightweight ``[earlier image omitted]``
  text markers while retaining the most recent ``lo_images`` images in full resolution
  AND preserving 100% of code, stdout, exceptions, and steering history.
"""

from __future__ import annotations

from typing import Any


def count_images_in_messages(messages: list[dict[str, Any]]) -> int:
    total = 0
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    total += 1
    return total


def compact_old_vision_images(
    messages: list[dict[str, Any]],
    *,
    keep_recent_images: int = 4,
    keep_turn0_images: bool = True,
    omit_placeholder: bool = True,
) -> tuple[list[dict[str, Any]], int]:
    """Demote older intermediate ``image_url`` parts to compact text placeholders (or drop cleanly).

    Returns ``(new_messages, num_demoted)``. Never mutates Turn 0 when
    ``keep_turn0_images=True``, preserving SGLang's Turn-0 RadixAttention prefix cache
    (~7600 tokens) across compactions! When ``omit_placeholder=False``, old ``image_url``
    parts are removed cleanly without injecting text markers inside ``<tool_response>``.
    """
    # Collect positions of all intermediate images (msg_idx >= 1 if keep_turn0_images)
    start_msg = 1 if keep_turn0_images else 0
    positions: list[tuple[int, int]] = []
    for mi in range(start_msg, len(messages)):
        content = messages[mi].get("content")
        if isinstance(content, list):
            for pi, part in enumerate(content):
                if isinstance(part, dict) and part.get("type") == "image_url":
                    positions.append((mi, pi))

    if len(positions) <= keep_recent_images:
        return messages, 0

    to_demote = set(positions[: len(positions) - keep_recent_images])
    demoted = 0
    out: list[dict[str, Any]] = []
    for mi, msg in enumerate(messages):
        content = msg.get("content")
        if mi < start_msg or not isinstance(content, list):
            out.append(msg)
            continue
        new_parts: list[dict[str, Any]] = []
        changed = False
        for pi, part in enumerate(content):
            if (mi, pi) in to_demote:
                demoted += 1
                changed = True
                if omit_placeholder:
                    # Merge cleanly into preceding text part to keep content structure minimal
                    marker = "[earlier observation image omitted]"
                    if new_parts and new_parts[-1].get("type") == "text":
                        new_parts[-1] = {
                            "type": "text",
                            "text": str(new_parts[-1].get("text", "")) + marker,
                        }
                    else:
                        new_parts.append({"type": "text", "text": marker})
            else:
                # Merge consecutive text parts if previous demotion made two adjacent texts
                if (
                    part.get("type") == "text"
                    and new_parts
                    and new_parts[-1].get("type") == "text"
                    and changed
                ):
                    new_parts[-1] = {
                        "type": "text",
                        "text": str(new_parts[-1].get("text", "")) + str(part.get("text", "")),
                    }
                else:
                    new_parts.append(part)
        if changed:
            copied = dict(msg)
            copied["content"] = new_parts
            out.append(copied)
        else:
            out.append(msg)
    return out, demoted


class HysteresisVisionWindow:
    """Append-only within epoch; compacts intermediate images only at high-water mark."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        hi_images: int = 14,
        lo_images: int = 4,
        max_prompt_tokens: int = 48000,
        omit_placeholder: bool = True,
    ) -> None:
        self.enabled = bool(enabled)
        self.hi_images = max(4, int(hi_images))
        self.lo_images = max(1, min(int(lo_images), self.hi_images - 2))
        self.max_prompt_tokens = int(max_prompt_tokens)
        self.omit_placeholder = bool(omit_placeholder)
        self.compactions = 0
        self.total_demoted = 0

    def would_compact(
        self, messages: list[dict[str, Any]], *, last_prompt_tokens: int = 0
    ) -> bool:
        """Read-only predicate matching :meth:`maybe_compact` without mutating state."""
        if not self.enabled or len(messages) < 4:
            return False
        n_imgs = count_images_in_messages(messages)
        n_inter = count_images_in_messages(messages[1:])
        over_imgs = n_imgs > self.hi_images and n_inter > self.lo_images
        over_toks = (
            last_prompt_tokens > self.max_prompt_tokens
            and n_inter >= self.lo_images + 4
        )
        return over_imgs or over_toks

    def maybe_compact(
        self, messages: list[dict[str, Any]], *, last_prompt_tokens: int = 0
    ) -> tuple[list[dict[str, Any]], bool]:
        """Compact ``messages`` iff hysteresis threshold is exceeded."""
        if not self.would_compact(messages, last_prompt_tokens=last_prompt_tokens):
            return messages, False
        new_msgs, demoted = compact_old_vision_images(
            messages,
            keep_recent_images=self.lo_images,
            keep_turn0_images=True,
            omit_placeholder=self.omit_placeholder,
        )
        if demoted > 0:
            self.compactions += 1
            self.total_demoted += demoted
            return new_msgs, True
        return messages, False
