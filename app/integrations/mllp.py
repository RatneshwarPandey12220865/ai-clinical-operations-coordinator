"""MLLP (Minimal Lower Layer Protocol) listener for HL7 v2 feeds from interface engines.

Frame: <VT 0x0b> message <FS 0x1c><CR 0x0d>. Every message is answered with an ACK frame.
Messages are processed as a configured service account, so RBAC scope and audit apply.
"""
import asyncio
import logging

from app.audit import log_event
from app.database import SessionLocal
from app.integrations.hl7 import HL7Processor
from app.models import User

START, END = b"\x0b", b"\x1c\x0d"
log = logging.getLogger(__name__)


def handle_message(raw: str, service_username: str) -> str:
    with SessionLocal() as db:
        user = db.query(User).filter(User.username == service_username, User.is_active.is_(True)).first()
        if user is None:
            from app.integrations.hl7 import build_ack

            return build_ack(None, "AR", "MLLP service account not found")
        result = HL7Processor(db, user).process(raw)
        log_event(db, user, "hl7_message", "integration", result.control_id,
                  {"channel": "mllp", "message_type": result.message_type, "ack": result.ack_code,
                   "report": result.report, "error": result.error},
                  outcome="success" if result.ack_code == "AA" else "failure")
        return result.ack


async def _serve_client(reader: asyncio.StreamReader, writer: asyncio.StreamWriter, service_username: str) -> None:
    buffer = b""
    try:
        while chunk := await reader.read(65536):
            buffer += chunk
            while START in buffer and END in buffer:
                start = buffer.index(START)
                end = buffer.index(END, start)
                raw = buffer[start + 1:end].decode("utf-8", errors="replace")
                buffer = buffer[end + len(END):]
                ack = await asyncio.to_thread(handle_message, raw, service_username)
                writer.write(START + ack.encode() + END)
                await writer.drain()
    except (ConnectionResetError, asyncio.IncompleteReadError):
        pass
    finally:
        writer.close()


async def serve(host: str, port: int, service_username: str) -> asyncio.base_events.Server:
    server = await asyncio.start_server(lambda r, w: _serve_client(r, w, service_username), host, port)
    log.info("MLLP listener on %s:%s (service account %s)", host, port, service_username)
    return server
