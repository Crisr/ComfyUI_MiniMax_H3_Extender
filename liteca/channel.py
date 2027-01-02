"""Sends a finished run's report to the browser tab that queued it, for the node's panel."""

from __future__ import annotations

import logging

logger = logging.getLogger("liteca")

#: The event the panel listens for.
EVENT = "liteca.report"


def publish(summary: str, counts: dict, facts: dict, node_id=None) -> None:
    """Send one run's report to the client that queued the prompt.

    Args:
        summary: One line saying what the run did.
        counts: Named numbers.
        facts: Named strings.
        node_id: The node the report belongs to; None sends nothing.
    """
    if node_id is None:
        return
    try:
        from server import PromptServer

        server = PromptServer.instance
        server.send_sync(
            EVENT,
            {"node": str(node_id), "summary": summary, "counts": counts, "facts": facts},
            server.client_id,
        )
    except Exception as error:
        logger.debug("the LiteCa report was not sent (%s)", error)
