"""
Thin async client for the speedrun-grader HTTP oracle. One place that
knows about /verify and /health so the solver code doesn't.
"""
import time
from datetime import datetime, timezone
import aiohttp
from dataclasses import dataclass, asdict
from typing import Optional


def _to_epoch(value, fallback: float) -> float:
    """
    The grader may report submitted_at/picked_at/answered_at as either a
    Unix epoch float/int or an ISO-8601 string, depending on server
    version -- normalize whatever we get to a float epoch so downstream
    arithmetic (e.g. `- t_run_start`) always works.
    """
    if value is None:
        return fallback
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            pass
        # Handle trailing "Z" (UTC) explicitly; otherwise, if the string
        # is naive (no offset), let datetime.timestamp()'s default
        # local-time interpretation apply -- matches typical
        # datetime.now().isoformat() logging on the same box as this
        # client, so client and server clocks stay comparable.
        try:
            if value.endswith("Z"):
                dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
            else:
                dt = datetime.fromisoformat(value)
            return dt.timestamp()
        except ValueError:
            return fallback
    return fallback


@dataclass
class VerifyResult:
    index: int
    candidate: str
    verdict: bool
    queue_wait_s: float
    toll_s: float
    latency_s: float
    submitted_at: float
    answered_at: float
    seq: int


class GraderClient:
    def __init__(self, base_url: str = "http://127.0.0.1:8077", agent_id: str = "solver"):
        self.base_url = base_url.rstrip("/")
        self.agent_id = agent_id
        self._session: Optional[aiohttp.ClientSession] = None

    async def __aenter__(self):
        self._session = aiohttp.ClientSession()
        return self

    async def __aexit__(self, *exc):
        if self._session:
            await self._session.close()

    async def health(self) -> dict:
        async with self._session.get(f"{self.base_url}/health") as r:
            return await r.json()

    async def verify(self, index: int, candidate: str) -> VerifyResult:
        """
        Fire a verification request. This coroutine only *returns* once the
        grader has answered (it queues server-side), but you can launch many
        of these concurrently with asyncio.create_task / asyncio.gather --
        the grader serializes them, you don't have to.
        """
        payload = {"index": index, "candidate": str(candidate), "agent_id": self.agent_id}
        client_submit_t = time.time()
        async with self._session.post(
            f"{self.base_url}/verify", json=payload, timeout=aiohttp.ClientTimeout(total=3600)
        ) as r:
            data = await r.json()
        client_answer_t = time.time()

        submitted_at = _to_epoch(data.get("submitted_at"), client_submit_t)
        answered_at = _to_epoch(data.get("answered_at"), client_answer_t)

        queue_wait_s = float(data.get("queue_wait_s", 0.0) or 0.0)
        toll_s = float(data.get("toll_s", 0.0) or 0.0)
        latency_s = float(data.get("latency_s") or (answered_at - submitted_at))

        return VerifyResult(
            index=index,
            candidate=str(candidate),
            verdict=bool(data["verdict"]),
            queue_wait_s=queue_wait_s,
            toll_s=toll_s,
            latency_s=latency_s,
            submitted_at=submitted_at,
            answered_at=answered_at,
            seq=data.get("seq", -1),
        )