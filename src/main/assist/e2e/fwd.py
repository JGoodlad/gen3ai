"""A loopback forwarder for the browser runs: 127.0.0.3:PORT -> 127.0.0.1:PORT (the run's own test service).

Why: the add-on tries the save port 9372 on the box's HOST first. On 127.0.0.1 that is the owner's save service, which
a test must never talk to. Addressed as 127.0.0.3, port 9372 has no listener, so the add-on falls back to the run's own
service (`e2e/lib.mjs` `refuseOwnersSavePort` refuses any address where it does listen).

    python fwd.py 127.0.0.3 9381
"""
import asyncio
import sys


async def pipe(r, w):
    try:
        while data := await r.read(65536):
            w.write(data)
            await w.drain()
    except (ConnectionError, asyncio.CancelledError):
        pass
    finally:
        w.close()


async def handle(r, w):
    try:
        r2, w2 = await asyncio.open_connection("127.0.0.1", int(sys.argv[2]))
    except OSError:
        w.close()
        return
    await asyncio.gather(pipe(r, w2), pipe(r2, w))


async def main():
    srv = await asyncio.start_server(handle, sys.argv[1], int(sys.argv[2]))
    async with srv:
        await srv.serve_forever()


if __name__ == "__main__":
    asyncio.run(main())
