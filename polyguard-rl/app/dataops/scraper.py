"""Controlled scraper facade."""

from __future__ import annotations

from app.dataops.web_agent import fetch_url


def scrape_allowed_page(url: str, allow_domains: list[str]) -> str:
    return fetch_url(url, allowed_domains=allow_domains)
