"""Fetch public data without granting study code an outbound network socket."""

import http.client
import ipaddress
import re
import socket
import ssl
import time
from urllib.parse import urlsplit, urljoin, parse_qsl


MAX_BYTES = 64 * 1024**2
MAX_REDIRECTS = 5


def endpoint(url):
    if (
        not isinstance(url, str)
        or len(url) > 4096
        or not url.isascii()
        or any(ord(c) <= 32 or ord(c) == 127 or c == "\\" for c in url)
    ):
        raise ValueError("Invalid public URL")
    parsed = urlsplit(url)
    if (
        parsed.scheme != "https"
        or parsed.port not in (443, None)
        or parsed.username is not None
        or parsed.fragment
        or not parsed.hostname
        or "%" in parsed.hostname
        or not re.fullmatch(r"[a-zA-Z0-9.:_-]+", parsed.hostname)
    ):
        raise ValueError("Only unauthenticated public HTTPS downloads are supported")
    return parsed


def public_url(url):
    parsed = endpoint(url)
    if any(
        re.search(r"token|secret|password|signature|auth|api[_-]?key|credential", key, re.I)
        for key, _ in parse_qsl(parsed.query, keep_blank_values=True)
    ):
        raise ValueError("Dataset requests cannot contain credentials")
    return url


def addresses(host):
    # Check all records and use the selected numeric address directly. Never
    # ask the TLS client or a redirect handler to resolve the hostname again.
    records = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
    if not records:
        raise ValueError("No public address")
    for _, _, _, _, address in records:
        ip = ipaddress.ip_address(address[0])
        if (
            not ip.is_global
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
            or ip.version == 6
            and (
                ip.ipv4_mapped
                or ip.sixtofour
                or ip.teredo
                or ip in ipaddress.ip_network("64:ff9b::/96")
            )
        ):
            raise ValueError("Non-public dataset endpoint")
    return records


def remaining(deadline):
    left = deadline - time.monotonic()
    if left <= 0:
        raise TimeoutError("Dataset deadline reached")
    return min(20, left)


def connect(host, deadline):
    context = ssl.create_default_context()
    for family, kind, proto, _, address in addresses(host):
        raw = socket.socket(family, kind, proto)
        try:
            raw.settimeout(remaining(deadline))
            raw.connect(address)
            return context.wrap_socket(raw, server_hostname=host)
        except OSError:
            raw.close()
    raise OSError("Public HTTPS connection failed")


def download(url, *, seconds):
    """No proxy, cookies, auth forwarding, automatic decompression or execution."""
    public_url(url)
    deadline = time.monotonic() + min(90, seconds)
    for _ in range(MAX_REDIRECTS + 1):
        parsed = endpoint(url)
        conn = http.client.HTTPSConnection(parsed.hostname, timeout=remaining(deadline))
        try:
            sock = conn.sock = connect(parsed.hostname, deadline)
            path = (parsed.path or "/") + ("?" + parsed.query if parsed.query else "")
            conn.request(
                "GET",
                path,
                headers={"Accept-Encoding": "identity", "User-Agent": "ScientistTwo-datasets/1"},
            )
            with conn.getresponse() as response:
                if response.status in {301, 302, 303, 307, 308} and response.getheader("Location"):
                    url = urljoin(url, response.getheader("Location"))
                    continue
                if (
                    response.status != 200
                    or response.getheader("Content-Encoding", "identity") != "identity"
                    or response.length is not None
                    and response.length > MAX_BYTES
                ):
                    raise ValueError("Unsupported or oversized dataset response")
                data = bytearray()
                while True:
                    if sock.fileno() >= 0:
                        sock.settimeout(remaining(deadline))
                    chunk = response.read1(min(65536, MAX_BYTES + 1 - len(data)))
                    if not chunk:
                        break
                    data.extend(chunk)
                    if len(data) > MAX_BYTES:
                        raise ValueError("Dataset exceeds the download limit")
                if not data or response.length:
                    raise ValueError("Empty or incomplete dataset")
                return bytes(data)
        finally:
            conn.close()
    raise ValueError("Too many dataset redirects")
