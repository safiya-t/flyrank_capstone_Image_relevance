import argparse
import time
from dataclasses import dataclass
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


DEFAULT_URL = "https://example.com/"
USER_AGENT = "FlyRankCapstone/1.0 (development scraper)"


class ScraperError(Exception):
    """Raised when a page cannot be fetched or is not a valid HTML response."""


@dataclass(frozen=True)
class ScrapedPage:
    url: str
    status_code: int
    content_type: str
    html: str


def fetch_page(url: str = DEFAULT_URL, timeout: float = 10, retries: int = 2) -> ScrapedPage:
    """Fetch one HTML page, retrying transient network and server errors."""
    parsed_url = urlsplit(url)
    if parsed_url.scheme not in {"http", "https"} or not parsed_url.hostname:
        raise ValueError("url must be an absolute HTTP or HTTPS URL")
    if timeout <= 0:
        raise ValueError("timeout must be greater than zero")
    if retries < 0:
        raise ValueError("retries cannot be negative")

    request = Request(url, headers={"User-Agent": USER_AGENT})

    for attempt in range(retries + 1):
        try:
            with urlopen(request, timeout=timeout) as response:
                content_type = response.headers.get_content_type()
                if response.status < 200 or response.status >= 300:
                    raise ScraperError(f"Unexpected HTTP status: {response.status}")
                if content_type != "text/html":
                    raise ScraperError(
                        f"Expected an HTML response, got {content_type}"
                    )

                body = response.read()
                if not body:
                    raise ScraperError("The server returned an empty response")

                charset = response.headers.get_content_charset() or "utf-8"
                try:
                    html = body.decode(charset)
                except (LookupError, UnicodeDecodeError) as error:
                    raise ScraperError(
                        f"Could not decode the HTML response using {charset}"
                    ) from error

                return ScrapedPage(
                    url=response.geturl(),
                    status_code=response.status,
                    content_type=content_type,
                    html=html,
                )
        except HTTPError as error:
            if error.code < 500 or attempt == retries:
                raise ScraperError(f"HTTP request failed with status {error.code}") from error
        except (TimeoutError, URLError, OSError) as error:
            if attempt == retries:
                raise ScraperError(f"Could not fetch {url}: {error}") from error

        time.sleep(min(0.5 * (attempt + 1), 2))

    raise ScraperError(f"Could not fetch {url}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch and validate one HTML page.")
    parser.add_argument("url", nargs="?", default=DEFAULT_URL)
    args = parser.parse_args()

    try:
        page = fetch_page(args.url)
    except (ScraperError, ValueError) as error:
        parser.error(str(error))

    print(f"URL: {page.url}")
    print(f"HTTP status: {page.status_code}")
    print(f"Content-Type: {page.content_type}")
    print(f"HTML characters: {len(page.html)}")


if __name__ == "__main__":
    main()
