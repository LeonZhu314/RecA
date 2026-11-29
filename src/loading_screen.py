"""Style the Streamlit status indicator before its frontend starts."""

from pathlib import Path

from starlette.datastructures import MutableHeaders
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import Response


class LoadingScreen(BaseHTTPMiddleware):
    def __init__(self, app):
        super().__init__(app)
        css = Path(__file__).with_suffix(".css").read_bytes()
        self.style = b"<style>" + css + b"</style>"

    async def dispatch(self, request, call_next):
        path = request.url.path.removeprefix(request.scope.get("root_path", ""))
        if request.method != "GET" or path not in {"", "/", "/index.html"}:
            return await call_next(request)

        # Request a full HTML document, even when the browser cached the stock shell.
        headers = MutableHeaders(scope=request.scope)
        for name in ("if-none-match", "if-modified-since", "range"):
            if name in headers:
                del headers[name]
        headers["accept-encoding"] = "identity"
        response = await call_next(request)
        if response.status_code != 200 or not response.headers.get("content-type", "").startswith("text/html"):
            return response

        body = b"".join([chunk async for chunk in response.body_iterator])
        body = body.replace(b"<head>", b"<head>" + self.style, 1)
        # React replaces this placeholder when it mounts the Streamlit interface.
        body = body.replace(b'<div id="root"></div>',
                            b'<div id="root"><div class="anime-startup-bar" role="progressbar" '
                            b'aria-label="Loading application"></div></div>', 1)
        for name in ("etag", "last-modified", "content-length", "accept-ranges"):
            if name in response.headers:
                del response.headers[name]
        response.headers["cache-control"] = "no-store"
        result = Response(body)
        result.raw_headers.extend(response.raw_headers)
        return result
