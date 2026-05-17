import requests
import pandas as pd

from bs4 import BeautifulSoup
from urllib.parse import urljoin

import re


MONTHS = (
    "января",
    "февраля",
    "марта",
    "апреля",
    "мая",
    "июня",
    "июля",
    "августа",
    "сентября",
    "октября",
    "ноября",
    "декабря",
)

DATE_PATTERN = re.compile(
    rf"^\d{{1,2}}\s+({'|'.join(MONTHS)})\s+\d{{4}}$",
    re.IGNORECASE,
)

STOP_LINES = {
    "Адрес:",
    "Телефон:",
    "Email:",
    "Связаться с нами:",
    "Все права защищены АО НИИМЭ © 2017.",
    "Главная",
    "Контакты",
}


# Блок констант для черновика
BASE_URL = "https://cok-niime.ru/news.php"
MAX_ARTICLES = 5

def get_soup(url: str) -> BeautifulSoup:
    response = requests.get(url)
    response.encoding = "utf-8"

    return BeautifulSoup(response.text, "html.parser")

def get_article_links(base_url: str, max_articles: int = 5) -> list[str]:
    soup = get_soup(base_url)

    links = []

    # На странице новостей ссылки на статьи лежат в заголовках h2
    for a_tag in soup.select("h2 a"):
        href = a_tag.get("href")

        if not href:
            continue

        full_url = urljoin(base_url, href)

        if full_url not in links:
            links.append(full_url)

        if len(links) >= max_articles:
            break

    return links

def get_clean_lines(soup: BeautifulSoup) -> list[str]:
    for tag in soup(["script", "style", "nav", "form"]):
        tag.decompose()

    raw_text = soup.get_text(separator="\n")

    lines = []

    for line in raw_text.splitlines():
        line = line.strip()

        if line:
            lines.append(line)

    return lines

def parse_article(article_url: str) -> dict:
    soup = get_soup(article_url)
    lines = get_clean_lines(soup)

    date_index = None

    for index, line in enumerate(lines):
        if DATE_PATTERN.match(line):
            date_index = index
            break

    if date_index is None:
        return {
            "link": article_url,
            "title": None,
            "date": None,
            "text": "\n".join(lines),
        }

    title = lines[date_index - 1] if date_index > 0 else None
    date = lines[date_index]

    article_lines = []

    for line in lines[date_index + 1:]:
        if line in STOP_LINES:
            break

        article_lines.append(line)

    article_text = "\n".join(article_lines)

    return {
        "link": article_url,
        "title": title,
        "date": date,
        "text": article_text,
    }

