import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from bs4 import BeautifulSoup
import pandas as pd

MAX_WORKERS = 20
TOTAL_PAGES = 100

info_names = ["Year of Release:", "Overall Rating:", "Language:", "Genre:",
              "MPAA Rating:", "Director:", "Actors:", "Plot:"]

my_headers = {"User-Agent": "Mozilla/5.0"}
thread_local = threading.local()


def get_session():
    # one Session per thread (requests.Session isn't guaranteed thread-safe)
    if not hasattr(thread_local, "session"):
        s = requests.Session()
        retry = Retry(total=3, backoff_factor=0.5,
                      status_forcelist=[429, 500, 502, 503, 504])
        adapter = HTTPAdapter(max_retries=retry, pool_connections=MAX_WORKERS,
                              pool_maxsize=MAX_WORKERS)
        s.mount("https://", adapter)
        s.mount("http://", adapter)
        s.headers.update(my_headers)
        thread_local.session = s
    return thread_local.session


def get_info(movie_text, info_name):
    start = movie_text.find(info_name)
    if start == -1:
        return ""
    start += len(info_name)

    end = len(movie_text)
    for name in info_names:
        place = movie_text.find(name, start)
        if place != -1 and place < end:
            end = place

    return " ".join(movie_text[start:end].split())


def scrape_page(page_num):
    url = "https://www.filmcrave.com/list_top_movie.php?page=" + str(page_num)
    response = get_session().get(url, timeout=20)
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")

    movies = []
    for h2 in soup.find_all("h2"):
        link = h2.find("a")
        if link is None or "movie_page_main" not in link.get("href", ""):
            continue

        movie_text = ""
        for thing in h2.next_elements:
            if thing.name in ("h2", "ul", "table"):
                break
            if thing.name is None:
                movie_text += str(thing) + " "

        rating_text = get_info(movie_text, "Overall Rating:")
        movies.append({
            "title": link.get_text().strip(),
            "year_of_release": get_info(movie_text, "Year of Release:"),
            "overall_rating": rating_text.split(" ")[0] if rating_text else "",
            "language": get_info(movie_text, "Language:"),
            "genre": get_info(movie_text, "Genre:"),
            "mpaa_rating": get_info(movie_text, "MPAA Rating:"),
            "director": get_info(movie_text, "Director:"),
            "actors": get_info(movie_text, "Actors:"),
            "plot": get_info(movie_text, "Plot:"),
        })
    return movies


results = {}
failed = []

with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
    futures = {pool.submit(scrape_page, p): p for p in range(1, TOTAL_PAGES + 1)}
    for future in as_completed(futures):
        page = futures[future]
        try:
            results[page] = future.result()
            print(f"Page {page}: {len(results[page])} movies")
        except Exception as e:
            failed.append(page)
            print(f"Page {page} failed: {e}")

# rebuild in page order
movies_list = [m for p in sorted(results) for m in results[p]]

empty_pages = [p for p in sorted(results) if not results[p]]
if empty_pages:
    print("Pages with no movies:", empty_pages)
if failed:
    print("Failed pages (rerun these):", sorted(failed))

df = pd.DataFrame(movies_list)
df.to_csv("filmcrave_top_1000.csv", index=False)
print("Movies Saved:", len(df))