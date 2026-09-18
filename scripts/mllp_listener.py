"""Run the HL7 v2 MLLP listener.

Usage: python -m scripts.mllp_listener [--host 0.0.0.0] [--port 2575] [--user integration]
The service account must exist (admin creates it; a coordinator account limits the feed to one department).
"""
import argparse
import asyncio
import logging

from app.config import get_settings
from app.database import init_db
from app.integrations.mllp import serve


async def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default=settings.mllp_host)
    parser.add_argument("--port", type=int, default=settings.mllp_port)
    parser.add_argument("--user", default="admin", help="service account username used for RBAC and audit")
    parser.add_argument("--no-migrate", action="store_true", help="skip schema migration (when the API owns it)")
    args = parser.parse_args()
    if not args.no_migrate:
        init_db()
    server = await serve(args.host, args.port, args.user)
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    asyncio.run(main())
