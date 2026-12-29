"""Tiny TCP forwarder: serves Open WebUI (container port 8080) on a free host port, because macOS AirPlay holds 7000.
Run in a throwaway container from the same image (no download):
  docker run -d --rm --name owui-port-3000 -p 127.0.0.1:3000:8080 \
    -v "$PWD/deploy/openwebui/forward.py:/fwd.py:ro" --entrypoint python ghcr.io/open-webui/open-webui:main \
    /fwd.py "$(docker inspect open-webui --format '{{(index .NetworkSettings.Networks "bridge").IPAddress}}')" 8080
"""
import asyncio
import sys

T = (sys.argv[1], int(sys.argv[2]))


async def pipe(r, w):
    try:
        while (b := await r.read(65536)):
            w.write(b)
            await w.drain()
    except Exception:
        pass
    finally:
        try:
            w.close()
        except Exception:
            pass


async def handle(cr, cw):
    try:
        ur, uw = await asyncio.open_connection(*T)
    except Exception:
        cw.close()
        return
    await asyncio.gather(pipe(cr, uw), pipe(ur, cw))


async def main():
    s = await asyncio.start_server(handle, "0.0.0.0", 8080)
    async with s:
        await s.serve_forever()


asyncio.run(main())
