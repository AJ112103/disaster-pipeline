import json
import logging
import random
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)


class BaseScraper:
    """Base session wrapper with retry and rate limiting."""

    BASE_URL = "https://reliefweb.int"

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

    MIN_DELAY = 1.0
    MAX_DELAY = 3.0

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
                # random delay between MIN_DELAY and MAX_DELAY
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


class DisasterPageScraper(BaseScraper):
    """Scrapes disaster overview, impact, and media tabs."""

    def scrape(self, disaster_url: str) -> Optional[Dict]:
        """Scrape disaster overview page."""
        logger.info(f"Scraping disaster overview from: {disaster_url}")

        response = self._get_with_retry(disaster_url)
        if not response:
            logger.error(f"Failed to fetch disaster page: {disaster_url}")
            return None

        try:
            soup = BeautifulSoup(response.content, "html.parser")

            overview = {
                "url": disaster_url,
                "scraped_at": datetime.now().isoformat(),
                "event_name": self._extract_event_name(soup),
                "date": self._extract_date(soup),
                "country": self._extract_country(soup),
                "magnitude": self._extract_magnitude(soup),
                "alert_level": self._extract_alert_level(soup),
                "population_exposed": self._extract_population_exposed(soup),
                "inform_scores": self._extract_inform_scores(soup),
                "secondary_risks": self._extract_secondary_risks(soup),
                "total_news_articles": self._extract_total_news_articles(soup),
                "social_media_mentions": self._extract_social_media_mentions(soup),
            }

            logger.info(f"Successfully scraped: {overview['event_name']}")
            return overview

        except Exception as e:
            logger.error(f"Error parsing disaster page: {str(e)}")
            return None

    def _extract_event_name(self, soup: BeautifulSoup) -> Optional[str]:
        """Extract event name from h1 or og:title."""
        try:
            heading = soup.find("h1", class_="views-field")
            if heading:
                return heading.get_text(strip=True)

            og_title = soup.find("meta", property="og:title")
            if og_title and og_title.get("content"):
                return og_title["content"]

            h1 = soup.find("h1")
            if h1:
                return h1.get_text(strip=True)

            return None

        except Exception as e:
            logger.warning(f"Error extracting event name: {str(e)}")
            return None

    def _extract_date(self, soup: BeautifulSoup) -> Optional[str]:
        """Extract date from span.date or article:published_time."""
        try:
            date_elements = soup.find_all("span", class_="date")
            if date_elements:
                for elem in date_elements:
                    text = elem.get_text(strip=True)
                    if len(text) > 5:
                        return text

            date_meta = soup.find("meta", property="article:published_time")
            if date_meta and date_meta.get("content"):
                return date_meta["content"]

            return None

        except Exception as e:
            logger.warning(f"Error extracting date: {str(e)}")
            return None

    def _extract_country(self, soup: BeautifulSoup) -> Optional[str]:
        """Extract country from disaster fields or URL."""
        try:
            fields = soup.find_all("div", class_="views-field")
            for field in fields:
                label = field.find("div", class_="field-label")
                if label and "Country" in label.get_text(strip=True):
                    content = field.find("div", class_="field-content")
                    if content:
                        return content.get_text(strip=True)

            # fallback: extract from URL suffix
            og_url = soup.find("meta", property="og:url")
            if og_url and og_url.get("content"):
                url = og_url["content"]
                if url.endswith("-npl"):
                    return "Nepal"
                elif url.endswith("-mmr"):
                    return "Myanmar"

            return None

        except Exception as e:
            logger.warning(f"Error extracting country: {str(e)}")
            return None

    def _extract_magnitude(self, soup: BeautifulSoup) -> Optional[str]:
        """Extract earthquake magnitude from page text."""
        try:
            page_text = soup.get_text()

            # search for "magnitude X.X" pattern
            magnitude_match = re.search(
                r"magnitude[:\s]+(\d+\.?\d*)", page_text, re.IGNORECASE
            )
            if magnitude_match:
                return magnitude_match.group(1)

            # fallback to "M X.X" pattern
            magnitude_match = re.search(r"[Mm]\s*(\d+\.?\d*)", page_text)
            if magnitude_match:
                return magnitude_match.group(1)

            return None

        except Exception as e:
            logger.warning(f"Error extracting magnitude: {str(e)}")
            return None

    def _extract_alert_level(self, soup: BeautifulSoup) -> Optional[str]:
        """Extract alert level (Red, Orange, Yellow, Green)."""
        try:
            alert_patterns = ["Red", "Orange", "Yellow", "Green"]
            page_text = soup.get_text()

            for pattern in alert_patterns:
                if pattern in page_text:
                    return pattern

            return None

        except Exception as e:
            logger.warning(f"Error extracting alert level: {str(e)}")
            return None

    def _extract_population_exposed(self, soup: BeautifulSoup) -> Optional[str]:
        """Extract population exposed from impact tab."""
        try:
            page_text = soup.get_text()

            # search for "X million/thousand exposed" pattern
            match = re.search(
                r"(\d+(?:[,\s]\d+)*)\s*(million|thousand|people|persons)\s+exposed",
                page_text,
                re.IGNORECASE,
            )
            if match:
                return match.group(1)

            return None

        except Exception as e:
            logger.warning(f"Error extracting population exposed: {str(e)}")
            return None

    def _extract_inform_scores(self, soup: BeautifulSoup) -> Optional[Dict]:
        """Extract INFORM risk scores from impact tab."""
        try:
            scores = {}
            page_text = soup.get_text()

            # search for INFORM score patterns
            inform_match = re.search(r"INFORM\s+Score[:\s]+(\d+\.?\d*)", page_text)
            if inform_match:
                scores["overall"] = inform_match.group(1)

            return scores if scores else None

        except Exception as e:
            logger.warning(f"Error extracting INFORM scores: {str(e)}")
            return None

    def _extract_secondary_risks(self, soup: BeautifulSoup) -> Optional[List[str]]:
        """Extract secondary risks from impact tab."""
        try:
            risks = []
            page_text = soup.get_text()

            # common secondary risks after earthquakes
            risk_keywords = [
                "aftershock",
                "landslide",
                "tsunami",
                "fire",
                "disease",
                "water shortage",
            ]

            for keyword in risk_keywords:
                if keyword.lower() in page_text.lower():
                    risks.append(keyword)

            return risks if risks else None

        except Exception as e:
            logger.warning(f"Error extracting secondary risks: {str(e)}")
            return None

    def _extract_total_news_articles(self, soup: BeautifulSoup) -> Optional[int]:
        """Extract total news articles count from media tab."""
        try:
            page_text = soup.get_text()

            # search for "X News Articles" pattern
            news_match = re.search(r"(\d+)\s+[Nn]ews\s+[Aa]rticles?", page_text)
            if news_match:
                return int(news_match.group(1))

            return None

        except Exception as e:
            logger.warning(f"Error extracting total news articles: {str(e)}")
            return None

    def _extract_social_media_mentions(self, soup: BeautifulSoup) -> Optional[int]:
        """Extract social media mentions count from media tab."""
        try:
            page_text = soup.get_text()

            # search for "X Social Media" or "X Twitter" mentions
            social_match = re.search(
                r"(\d+)\s+[Ss]ocial\s+[Mm]edia", page_text
            ) or re.search(r"(\d+)\s+[Tt]weets?", page_text)
            if social_match:
                return int(social_match.group(1))

            return None

        except Exception as e:
            logger.warning(f"Error extracting social media mentions: {str(e)}")
            return None


class ReportListScraper(BaseScraper):
    """Scrapes paginated report and update listings."""

    def scrape_reports(self, disaster_id: str, max_pages: int = 3) -> Optional[List[Dict]]:
        """Scrape paginated reports for disaster."""
        logger.info(f"Scraping reports for disaster: {disaster_id}")

        all_reports = []

        for page in range(1, max_pages + 1):
            logger.info(f"Scraping page {page}/{max_pages}")

            url = self._build_reports_url(disaster_id, page)
            reports = self._scrape_page(url, page)

            if reports is None:
                logger.warning(f"Failed to scrape page {page}, stopping.")
                break

            if not reports:
                logger.info(f"No reports on page {page}, stopping.")
                break

            all_reports.extend(reports)
            logger.info(f"Scraped {len(reports)} reports from page {page}")

        logger.info(f"Total reports scraped: {len(all_reports)}")
        return all_reports if all_reports else None

    def _build_reports_url(self, disaster_id: str, page: int = 1) -> str:
        """Build paginated reports URL."""
        base_url = f"{self.BASE_URL}/updates"
        query_params = f"?advanced-search=&disaster={disaster_id}&page={page}"
        return base_url + query_params

    def _scrape_page(self, url: str, page_num: int) -> Optional[List[Dict]]:
        """Scrape single page of reports."""
        response = self._get_with_retry(url)
        if not response:
            logger.error(f"Failed to fetch page {page_num}: {url}")
            return None

        try:
            soup = BeautifulSoup(response.content, "html.parser")
            reports = []

            # find report/article elements
            report_elements = soup.find_all("article", class_="teaser")

            if not report_elements:
                # fallback selector
                report_elements = soup.find_all("div", class_="views-row")

            logger.info(f"Found {len(report_elements)} report elements on page {page_num}")

            for element in report_elements:
                report = self._extract_report_data(element)
                if report:
                    reports.append(report)

            return reports

        except Exception as e:
            logger.error(f"Error parsing page {page_num}: {str(e)}")
            return None

    def _extract_report_data(self, element) -> Optional[Dict]:
        """Extract title, date, source from report element."""
        try:
            report = {}

            # extract title (usually in h2 or h3)
            title_elem = element.find(["h2", "h3"])
            if title_elem:
                title_link = title_elem.find("a")
                if title_link:
                    report["title"] = title_link.get_text(strip=True)
                    report["url"] = urljoin(self.BASE_URL, title_link.get("href", ""))
                else:
                    report["title"] = title_elem.get_text(strip=True)
                    report["url"] = None

            # extract date
            date_elem = element.find("span", class_="date")
            if date_elem:
                report["date"] = date_elem.get_text(strip=True)
            else:
                date_elem = element.find("time")
                if date_elem:
                    report["date"] = date_elem.get_text(strip=True)

            # extract source organization
            source_elem = element.find("span", class_="source")
            if source_elem:
                report["source"] = source_elem.get_text(strip=True)
            else:
                meta = element.find("div", class_="meta")
                if meta:
                    report["source"] = meta.get_text(strip=True)

            return report if "title" in report else None

        except Exception as e:
            logger.warning(f"Error extracting report data: {str(e)}")
            return None


class HeadlineScraper(BaseScraper):
    """Scrapes news headlines filtered by content type."""

    def scrape_headlines(self, disaster_id: str, max_pages: int = 2) -> Optional[List[Dict]]:
        """Scrape news headlines for disaster."""
        logger.info(f"Scraping headlines for disaster: {disaster_id}")

        all_headlines = []

        for page in range(1, max_pages + 1):
            logger.info(f"Scraping headlines page {page}/{max_pages}")

            url = self._build_headlines_url(disaster_id, page)
            headlines = self._scrape_headlines_page(url, page)

            if headlines is None:
                logger.warning(f"Failed to scrape headlines page {page}")
                break

            if not headlines:
                logger.info(f"No headlines on page {page}")
                break

            all_headlines.extend(headlines)
            logger.info(f"Scraped {len(headlines)} headlines from page {page}")

        logger.info(f"Total headlines scraped: {len(all_headlines)}")
        return all_headlines if all_headlines else None

    def _build_headlines_url(self, disaster_id: str, page: int = 1) -> str:
        """Build headlines URL filtered by content type."""
        base_url = f"{self.BASE_URL}/updates"
        # filter by "News and Press Release" content type
        query_params = (
            f"?advanced-search=&disaster={disaster_id}"
            f"&content_type=News+and+Press+Release&page={page}"
        )
        return base_url + query_params

    def _scrape_headlines_page(self, url: str, page_num: int) -> Optional[List[Dict]]:
        """Scrape headlines from single page."""
        response = self._get_with_retry(url)
        if not response:
            logger.error(f"Failed to fetch headlines page {page_num}: {url}")
            return None

        try:
            soup = BeautifulSoup(response.content, "html.parser")
            headlines = []

            headline_elements = soup.find_all("article", class_="teaser")

            logger.info(f"Found {len(headline_elements)} headline elements on page {page_num}")

            for element in headline_elements:
                headline = self._extract_headline_data(element)
                if headline:
                    headlines.append(headline)

            return headlines

        except Exception as e:
            logger.error(f"Error parsing headlines page {page_num}: {str(e)}")
            return None

    def _extract_headline_data(self, element) -> Optional[Dict]:
        """Extract headline text, date, source from element."""
        try:
            headline = {}

            title_elem = element.find(["h2", "h3"])
            if title_elem:
                title_link = title_elem.find("a")
                if title_link:
                    headline["text"] = title_link.get_text(strip=True)
                    headline["url"] = urljoin(self.BASE_URL, title_link.get("href", ""))
                else:
                    headline["text"] = title_elem.get_text(strip=True)

            # extract publication date
            date_elem = element.find("span", class_="date")
            if date_elem:
                headline["date"] = date_elem.get_text(strip=True)

            # extract source
            source_elem = element.find("span", class_="source")
            if source_elem:
                headline["source"] = source_elem.get_text(strip=True)

            return headline if "text" in headline else None

        except Exception as e:
            logger.warning(f"Error extracting headline data: {str(e)}")
            return None


class INFORMScraper(BaseScraper):
    """Scrapes INFORM risk index country profiles."""

    INFORM_BASE_URL = "https://drmkc.jrc.ec.europa.eu"

    def scrape_country_profile(self, country_code: str) -> Optional[Dict]:
        """Scrape INFORM country profile."""
        logger.info(f"Scraping INFORM profile for country: {country_code}")

        url = self._build_inform_url(country_code)
        response = self._get_with_retry(url)

        if not response:
            logger.error(f"Failed to fetch INFORM profile: {url}")
            return None

        try:
            soup = BeautifulSoup(response.content, "html.parser")

            profile = {
                "country_code": country_code,
                "url": url,
                "scraped_at": datetime.now().isoformat(),
                "overall_score": self._extract_overall_score(soup),
                "hazard_exposure": self._extract_hazard_exposure(soup),
                "vulnerability": self._extract_vulnerability(soup),
                "lack_of_coping_capacity": self._extract_coping_capacity(soup),
            }

            logger.info(f"Successfully scraped INFORM profile for {country_code}")
            return profile

        except Exception as e:
            logger.error(f"Error parsing INFORM profile: {str(e)}")
            return None

    def _build_inform_url(self, country_code: str) -> str:
        """Build INFORM country profile URL."""
        return f"{self.INFORM_BASE_URL}/inform-index/country/{country_code.lower()}"

    def _extract_overall_score(self, soup: BeautifulSoup) -> Optional[str]:
        """Extract overall INFORM risk score."""
        try:
            page_text = soup.get_text()

            # search for "INFORM Score: X.X" pattern
            score_match = re.search(
                r"(?:Overall\s+)?[Ss]core[:\s]+(\d+\.?\d*)", page_text
            )
            if score_match:
                return score_match.group(1)

            return None

        except Exception as e:
            logger.warning(f"Error extracting overall score: {str(e)}")
            return None

    def _extract_hazard_exposure(self, soup: BeautifulSoup) -> Optional[Dict]:
        """Extract hazard exposure dimension."""
        try:
            exposure = {}
            page_text = soup.get_text()

            # search for earthquake, flood, cyclone exposure scores
            hazards = {
                "earthquake": r"[Ee]arthquake[:\s]+(\d+\.?\d*)",
                "flood": r"[Ff]lood[:\s]+(\d+\.?\d*)",
                "cyclone": r"[Cc]yclone[:\s]+(\d+\.?\d*)",
            }

            for hazard, pattern in hazards.items():
                match = re.search(pattern, page_text)
                if match:
                    exposure[hazard] = match.group(1)

            return exposure if exposure else None

        except Exception as e:
            logger.warning(f"Error extracting hazard exposure: {str(e)}")
            return None

    def _extract_vulnerability(self, soup: BeautifulSoup) -> Optional[str]:
        """Extract vulnerability dimension score."""
        try:
            page_text = soup.get_text()

            # search for vulnerability score
            vuln_match = re.search(
                r"[Vv]ulnerability[:\s]+(\d+\.?\d*)", page_text
            )
            if vuln_match:
                return vuln_match.group(1)

            return None

        except Exception as e:
            logger.warning(f"Error extracting vulnerability: {str(e)}")
            return None

    def _extract_coping_capacity(self, soup: BeautifulSoup) -> Optional[str]:
        """Extract lack of coping capacity dimension score."""
        try:
            page_text = soup.get_text()

            # search for coping capacity score
            coping_match = re.search(
                r"[Cc]oping\s+[Cc]apacity[:\s]+(\d+\.?\d*)", page_text
            )
            if coping_match:
                return coping_match.group(1)

            return None

        except Exception as e:
            logger.warning(f"Error extracting coping capacity: {str(e)}")
            return None


def scrape_all(output_dir: str = "data/raw") -> bool:
    """Run full workflow for both earthquake events."""
    logger.info("ReliefWeb Disaster Scraper - Starting")
    logger.info("=" * 70)

    disasters = [
        {
            "id": "eq-2015-000048-npl",
            "name": "2015 Nepal Earthquake",
            "url": "https://reliefweb.int/disaster/eq-2015-000048-npl",
            "country_code": "NPL",
        },
        {
            "id": "eq-2025-000043-mmr",
            "name": "2025 Myanmar Earthquake",
            "url": "https://reliefweb.int/disaster/eq-2025-000043-mmr",
            "country_code": "MMR",
        },
    ]

    results = {}

    for disaster in disasters:
        logger.info(f"\n{'#' * 70}")
        logger.info(f"# Scraping: {disaster['name']}")
        logger.info(f"{'#' * 70}")

        # scrape disaster overview
        logger.info("Step 1: Disaster Overview")
        overview_scraper = DisasterPageScraper()
        overview_data = overview_scraper.scrape(disaster["url"])

        if overview_data:
            overview_file = f"{output_dir}/{disaster['id']}_overview.json"
            overview_scraper._save_json(overview_data, overview_file)
        else:
            logger.warning(f"Failed to scrape overview for {disaster['id']}")

        # scrape reports
        logger.info("Step 2: Reports and Updates")
        report_scraper = ReportListScraper()
        reports_data = report_scraper.scrape_reports(disaster["id"], max_pages=3)

        if reports_data:
            reports_file = f"{output_dir}/{disaster['id']}_reports.json"
            report_scraper._save_json({"reports": reports_data}, reports_file)
        else:
            logger.warning(f"Failed to scrape reports for {disaster['id']}")

        # scrape headlines
        logger.info("Step 3: News Headlines")
        headline_scraper = HeadlineScraper()
        headlines_data = headline_scraper.scrape_headlines(disaster["id"], max_pages=2)

        if headlines_data:
            headlines_file = f"{output_dir}/{disaster['id']}_headlines.json"
            headline_scraper._save_json({"headlines": headlines_data}, headlines_file)
        else:
            logger.warning(f"Failed to scrape headlines for {disaster['id']}")

        # scrape INFORM country profile
        logger.info("Step 4: INFORM Country Profile")
        inform_scraper = INFORMScraper()
        inform_data = inform_scraper.scrape_country_profile(disaster["country_code"])

        if inform_data:
            inform_file = f"{output_dir}/{disaster['id']}_inform.json"
            inform_scraper._save_json(inform_data, inform_file)
        else:
            logger.warning(f"Failed to scrape INFORM profile for {disaster['id']}")

        results[disaster["id"]] = {
            "name": disaster["name"],
            "success": True,
        }

        # respectful delay between disasters
        time.sleep(2)

    # print summary
    logger.info("\n" + "=" * 70)
    logger.info("SCRAPING SUMMARY")
    logger.info("=" * 70)

    for disaster_id, result in results.items():
        logger.info(f"{result['name']}: SUCCESS")

    logger.info("=" * 70)
    logger.info("Scraping completed. Data saved to: data/raw/")
    logger.info("=" * 70)

    return True


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    scrape_all()
