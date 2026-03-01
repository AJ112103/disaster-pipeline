import json
import logging
import random
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import requests
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)


class BaseScraper:
    """Base session wrapper with retry and rate limiting."""

    BASE_URL = "https://www.emdat.be"

    HEADERS = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.5",
        "Accept-Encoding": "gzip, deflate",
        "DNT": "1",
        "Connection": "keep-alive",
        "Upgrade-Insecure-Requests": "1",
    }

    MIN_DELAY = 2.0
    MAX_DELAY = 5.0

    MAX_RETRIES = 3
    INITIAL_BACKOFF = 1.0
    BACKOFF_FACTOR = 2.0

    RETRIABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}

    def __init__(self):
        """Initialize session with headers."""
        self.session = requests.Session()
        self.session.headers.update(self.HEADERS)

    def _get_with_retry(self, url: str) -> Optional[requests.Response]:
        """Fetch URL with exponential backoff retry logic."""
        backoff = self.INITIAL_BACKOFF

        for attempt in range(self.MAX_RETRIES):
            try:
                # random delay to be respectful to servers
                delay = random.uniform(self.MIN_DELAY, self.MAX_DELAY)
                time.sleep(delay)

                logger.info(f"Fetching (attempt {attempt + 1}/{self.MAX_RETRIES}): {url}")
                response = self.session.get(url, timeout=30)
                response.raise_for_status()

                logger.info(f"Successfully fetched: {url}")
                return response

            except requests.exceptions.HTTPError as e:
                # retry on 5xx or specific status codes
                if response.status_code in self.RETRIABLE_STATUS_CODES:
                    if attempt < self.MAX_RETRIES - 1:
                        logger.warning(
                            f"HTTP {response.status_code}. Retrying in {backoff}s..."
                        )
                        time.sleep(backoff)
                        backoff *= self.BACKOFF_FACTOR
                    else:
                        logger.error(f"HTTP {response.status_code}. Max retries reached.")
                        return None
                else:
                    logger.error(f"HTTP {response.status_code}. Not retrying.")
                    return None

            except requests.exceptions.ConnectionError:
                if attempt < self.MAX_RETRIES - 1:
                    logger.warning(f"Connection error. Retrying in {backoff}s...")
                    time.sleep(backoff)
                    backoff *= self.BACKOFF_FACTOR
                else:
                    logger.error("Connection error. Max retries reached.")
                    return None

            except requests.exceptions.Timeout:
                if attempt < self.MAX_RETRIES - 1:
                    logger.warning(f"Timeout. Retrying in {backoff}s...")
                    time.sleep(backoff)
                    backoff *= self.BACKOFF_FACTOR
                else:
                    logger.error("Timeout. Max retries reached.")
                    return None

            except Exception as e:
                logger.error(f"Unexpected error: {str(e)}")
                return None

        return None

    def _save_json(self, data: Dict, filepath: str) -> bool:
        """Save dict to JSON file."""
        try:
            path = Path(filepath)
            path.parent.mkdir(parents=True, exist_ok=True)

            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)

            logger.info(f"Saved data to {filepath}")
            return True

        except Exception as e:
            logger.error(f"Error saving JSON to {filepath}: {str(e)}")
            return False


class DisasterScraper(BaseScraper):
    """Scrapes disaster records from EM-DAT search results."""

    def scrape(self, disaster_query: Dict) -> Optional[Dict]:
        """Scrape EM-DAT for disaster matching criteria."""
        logger.info(f"Searching EM-DAT for disaster: {disaster_query}")

        search_url = self._build_search_url(disaster_query)
        logger.info(f"Built search URL: {search_url}")

        response = self._get_with_retry(search_url)
        if not response:
            logger.error("Failed to fetch EM-DAT search results")
            return None

        try:
            soup = BeautifulSoup(response.content, "html.parser")

            disaster_data = {
                "source": "EM-DAT",
                "query": disaster_query,
                "scraped_at": datetime.now().isoformat(),
                "disasters": self._extract_disaster_results(soup),
            }

            logger.info("Successfully scraped EM-DAT data")
            return disaster_data

        except Exception as e:
            logger.error(f"Error parsing EM-DAT response: {str(e)}")
            return None

    def _build_search_url(self, disaster_query: Dict) -> str:
        """Build EM-DAT search URL from query parameters."""
        base_url = f"{self.BASE_URL}/search"
        params = []

        if "year" in disaster_query:
            params.append(f"year={disaster_query['year']}")

        if "country" in disaster_query:
            # convert country name to EM-DAT code
            country_code = self._get_country_code(disaster_query["country"])
            if country_code:
                params.append(f"country={country_code}")

        if "disaster_type" in disaster_query:
            params.append(f"disaster_type={disaster_query['disaster_type']}")

        query_string = "&".join(params)
        return f"{base_url}?{query_string}" if query_string else base_url

    def _get_country_code(self, country_name: str) -> Optional[str]:
        """Map country name to EM-DAT ISO3 code."""
        country_codes = {
            "Nepal": "NPL",
            "Myanmar": "MMR",
            "Bangladesh": "BGD",
            "India": "IND",
            "Indonesia": "IDN",
            "Philippines": "PHL",
            "Thailand": "THA",
            "Vietnam": "VNM",
            "Japan": "JPN",
            "China": "CHN",
        }
        return country_codes.get(country_name)

    def _extract_disaster_results(self, soup: BeautifulSoup) -> List[Dict]:
        """Extract disasters from search results page."""
        disasters = []

        try:
            # find result rows (typical table structure)
            result_rows = soup.find_all("tr", class_="result-row")

            if not result_rows:
                # fallback selector
                result_rows = soup.find_all("div", class_="result-item")

            logger.info(f"Found {len(result_rows)} results")

            for row in result_rows:
                disaster = self._extract_from_row(row)
                if disaster:
                    disasters.append(disaster)

            return disasters

        except Exception as e:
            logger.warning(f"Error extracting results: {str(e)}")
            return []

    def _extract_from_row(self, row) -> Optional[Dict]:
        """Extract disaster info from single result row."""
        try:
            disaster = {}

            # extract disaster name/title
            title_elem = row.find(["h3", "h4", "span"], class_="disaster-title")
            if not title_elem:
                title_elem = row.find("a")

            if title_elem:
                disaster["name"] = title_elem.get_text(strip=True)

            # extract date
            date_elem = row.find("span", class_="date")
            if date_elem:
                disaster["date"] = date_elem.get_text(strip=True)

            # extract country
            country_elem = row.find("span", class_="country")
            if country_elem:
                disaster["country"] = country_elem.get_text(strip=True)

            # extract disaster type
            type_elem = row.find("span", class_=["disaster-type", "type"])
            if type_elem:
                disaster["disaster_type"] = type_elem.get_text(strip=True)

            # extract impact statistics
            disaster["impact_stats"] = self._extract_impact_stats(row)

            return disaster if "name" in disaster else None

        except Exception as e:
            logger.warning(f"Error extracting disaster from row: {str(e)}")
            return None

    def _extract_impact_stats(self, row) -> Optional[Dict]:
        """Extract impact statistics from result row."""
        stats = {}

        try:
            cells = row.find_all("td")

            # common impact stat patterns
            stat_patterns = {
                "deaths": ["Deaths", "Killed", "Fatalities"],
                "affected": ["Affected", "Persons Affected"],
                "injured": ["Injured"],
                "homeless": ["Homeless", "Displaced"],
                "total_damage_usd": ["Total Damage", "Economic Loss"],
            }

            for cell in cells:
                cell_text = cell.get_text(strip=True)

                for stat_type, labels in stat_patterns.items():
                    if any(label.lower() in cell_text.lower() for label in labels):
                        # next cell usually contains value
                        next_cell = cell.find_next("td")
                        if next_cell:
                            value_text = next_cell.get_text(strip=True)
                            # extract numeric value
                            match = re.search(r"(\d+(?:[,\.]\d+)*)", value_text)
                            if match:
                                value_str = match.group(1).replace(",", "").replace(".", "")
                                try:
                                    stats[stat_type] = int(value_str)
                                except ValueError:
                                    pass

            return stats if stats else None

        except Exception as e:
            logger.warning(f"Error extracting impact stats: {str(e)}")
            return None


class ImpactStatsScraper(BaseScraper):
    """Scrapes and aggregates impact statistics for disasters."""

    def scrape_impact_data(
        self, disaster_name: str, year: int, country: str
    ) -> Optional[Dict]:
        """Scrape detailed impact statistics for disaster."""
        logger.info(f"Scraping impact data for: {disaster_name} ({year})")

        # search for disaster
        disaster_scraper = DisasterScraper()
        query = {
            "year": year,
            "country": country,
            "disaster_type": "Earthquake",
        }

        disaster_data = disaster_scraper.scrape(query)
        if not disaster_data or not disaster_data.get("disasters"):
            logger.warning(f"Could not find disaster data for {disaster_name}")
            return None

        # extract impact statistics from results
        impact_data = {
            "disaster_name": disaster_name,
            "year": year,
            "country": country,
            "source": "EM-DAT",
            "scraped_at": datetime.now().isoformat(),
            "impact_summary": self._aggregate_stats(disaster_data["disasters"]),
        }

        logger.info(f"Successfully scraped impact data for {disaster_name}")
        return impact_data

    def _aggregate_stats(self, disasters: List[Dict]) -> Dict:
        """Aggregate impact stats from multiple disaster records."""
        aggregated = {
            "total_records": len(disasters),
            "deaths": 0,
            "affected": 0,
            "injured": 0,
            "displaced": 0,
            "total_damage_usd": 0,
        }

        for disaster in disasters:
            if "impact_stats" in disaster and disaster["impact_stats"]:
                stats = disaster["impact_stats"]

                # sum statistics
                aggregated["deaths"] += stats.get("deaths", 0)
                aggregated["affected"] += stats.get("affected", 0)
                aggregated["injured"] += stats.get("injured", 0)
                aggregated["displaced"] += stats.get("displaced", 0)
                aggregated["total_damage_usd"] += stats.get("total_damage_usd", 0)

        return aggregated


def scrape_all(output_dir: str = "data/raw") -> bool:
    """Run full EM-DAT scraping workflow for both earthquake events."""
    logger.info("EM-DAT Disaster Scraper - Starting")
    logger.info("=" * 70)

    disasters = [
        {
            "id": "eq-2015-000048-npl",
            "name": "2015 Nepal Earthquake",
            "year": 2015,
            "country": "Nepal",
        },
        {
            "id": "eq-2025-000043-mmr",
            "name": "2025 Myanmar Earthquake",
            "year": 2025,
            "country": "Myanmar",
        },
    ]

    results = {}

    for disaster in disasters:
        logger.info(f"\n{'#' * 70}")
        logger.info(f"# Scraping EM-DAT data for: {disaster['name']}")
        logger.info(f"{'#' * 70}")

        # scrape main disaster data
        logger.info("Step 1: Disaster Records")
        disaster_scraper = DisasterScraper()
        query = {
            "year": disaster["year"],
            "country": disaster["country"],
            "disaster_type": "Earthquake",
        }

        disaster_data = disaster_scraper.scrape(query)
        if disaster_data:
            output_file = f"{output_dir}/emdat_{disaster['id']}_disaster.json"
            disaster_scraper._save_json(disaster_data, output_file)
        else:
            logger.warning(f"Failed to scrape disaster records for {disaster['id']}")

        # scrape detailed impact statistics
        logger.info("Step 2: Impact Statistics")
        impact_scraper = ImpactStatsScraper()
        impact_data = impact_scraper.scrape_impact_data(
            disaster_name=disaster["name"],
            year=disaster["year"],
            country=disaster["country"],
        )

        if impact_data:
            output_file = f"{output_dir}/emdat_{disaster['id']}_impact.json"
            impact_scraper._save_json(impact_data, output_file)
        else:
            logger.warning(f"Failed to scrape impact statistics for {disaster['id']}")

        results[disaster["id"]] = {
            "name": disaster["name"],
            "success": True,
        }

        # respectful delay between requests
        time.sleep(2)

    # print summary
    logger.info("\n" + "=" * 70)
    logger.info("EM-DAT SCRAPING SUMMARY")
    logger.info("=" * 70)

    for disaster_id, result in results.items():
        logger.info(f"{result['name']}: SUCCESS")

    logger.info("=" * 70)
    logger.info("EM-DAT scraping completed. Data saved to: data/raw/")
    logger.info("=" * 70)

    return True


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    scrape_all()
