# SPDX-License-Identifier: FSL-1.1-ALv2
"""SGLang general plugin entry point (`sglang.srt.plugins`) for Inkling-2 Trellis."""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

_REGISTERED = False


def register_plugin() -> None:
    """Register Inkling-2 Trellis quantization, model hooks, and global TQ KV pool in SGLang."""
    global _REGISTERED
    if _REGISTERED:
        return
    _REGISTERED = True

    from .hooks import install_inkling2_trellis_hooks

    install_inkling2_trellis_hooks()
    logger.info("Registered sglang-trellis Inkling-2 plugin hooks")
