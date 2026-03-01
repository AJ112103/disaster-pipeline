#!/usr/bin/env python3
"""
Disaster analysis pipeline: 2015 Nepal vs 2025 Myanmar earthquake comparison.
Author: Aamer Jalan
"""

import argparse
import sys
import logging
import time
from pathlib import Path
from datetime import datetime

try:
    from scraper.reliefweb_scraper import ReliefWebScraper
    from scraper.emdat_scraper import EMDATScraper
    from analysis.nlp_pipeline import NLPAnalysisPipeline
    from analysis.insights import DisasterInsights
    from report.generate_report import IntelligenceBriefGenerator
except ImportError as e:
    print(f"Import error: {e}")
    sys.exit(1)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('disaster_pipeline.log')
    ]
)
logger = logging.getLogger(__name__)


class DisasterPipeline:
    """Orchestrates pipeline: scraping, NLP, analysis, report generation."""

    def __init__(self, data_dir="data", output_dir="output",
                 skip_scraper=False, report_only=False, verbose=False):
        """Initialize pipeline with config."""
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.skip_scraper = skip_scraper
        self.report_only = report_only
        self.verbose = verbose

        self.data_dir.mkdir(parents=True, exist_ok=True)
        (self.data_dir / "raw").mkdir(parents=True, exist_ok=True)
        (self.data_dir / "cleaned").mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        if self.verbose:
            logger.setLevel(logging.DEBUG)

        logger.info(f"Pipeline init: data={self.data_dir}, output={self.output_dir}")

    def step_1_scrape_data(self) -> bool:
        """Scrape ReliefWeb and EM-DAT for 2015 Nepal and 2025 Myanmar."""
        logger.info("=" * 60)
        logger.info("STEP 1: DATA SCRAPING")
        logger.info("=" * 60)
        start = time.time()

        cleaned_dir = self.data_dir / "cleaned"
        if self.skip_scraper and (cleaned_dir / "consolidated_headlines.csv").exists():
            logger.info("Skipping scraper - using existing data")
            return True

        try:
            logger.info("Init ReliefWeb scraper...")
            reliefweb = ReliefWebScraper(
                output_dir=str(self.data_dir / "raw"),
                rate_limit=1.0
            )

            logger.info("Init EM-DAT scraper...")
            emdat = EMDATScraper(output_dir=str(self.data_dir / "raw"))

            events = ["Nepal 2015", "Myanmar 2025"]
            for event in events:
                logger.info(f"Scraping {event}...")
                reliefweb_results = reliefweb.scrape_event(event)
                emdat_results = emdat.scrape_event(event)
                logger.info(f"Completed {event}: {len(reliefweb_results) + len(emdat_results)} records")

            elapsed = time.time() - start
            logger.info(f"Step 1 done ({elapsed:.1f}s)")
            return True

        except Exception as e:
            logger.error(f"Scraping failed: {e}")
            return False

    def step_2_nlp_pipeline(self) -> bool:
        """Run NLP analysis: sentiment, entities, normalization."""
        logger.info("\n" + "=" * 60)
        logger.info("STEP 2: NLP ANALYSIS")
        logger.info("=" * 60)
        start = time.time()

        try:
            nlp = NLPAnalysisPipeline(
                data_dir=str(self.data_dir),
                verbose=self.verbose
            )

            logger.info("Processing sentiment and entities...")
            nlp.process_all_events()

            elapsed = time.time() - start
            logger.info(f"Step 2 done ({elapsed:.1f}s)")
            return True

        except Exception as e:
            logger.error(f"NLP pipeline failed: {e}")
            return False

    def step_3_comparative_insights(self) -> bool:
        """Generate comparative analysis across events."""
        logger.info("\n" + "=" * 60)
        logger.info("STEP 3: COMPARATIVE INSIGHTS")
        logger.info("=" * 60)
        start = time.time()

        try:
            insights = DisasterInsights(
                data_dir=str(self.data_dir),
                verbose=self.verbose
            )

            logger.info("Analyzing response delta...")
            insights.analyze_response_delta()

            logger.info("Analyzing entities...")
            insights.analyze_entity_recognition()

            logger.info("Analyzing sentiment volatility...")
            insights.analyze_sentiment_volatility()

            logger.info("Calculating forgotten crisis index...")
            insights.analyze_forgotten_crisis()

            logger.info("Benchmarking vulnerability...")
            insights.analyze_vulnerability()

            elapsed = time.time() - start
            logger.info(f"Step 3 done ({elapsed:.1f}s)")
            return True

        except Exception as e:
            logger.error(f"Insights analysis failed: {e}")
            return False

    def step_4_generate_report(self) -> bool:
        """Generate intelligence brief PDF."""
        logger.info("\n" + "=" * 60)
        logger.info("STEP 4: REPORT GENERATION")
        logger.info("=" * 60)
        start = time.time()

        try:
            report_gen = IntelligenceBriefGenerator(
                data_dir=str(self.data_dir),
                output_dir=str(self.output_dir),
                verbose=self.verbose
            )

            logger.info("Generating PDF...")
            pdf_path = report_gen.generate()

            elapsed = time.time() - start
            logger.info(f"Report generated: {pdf_path} ({elapsed:.1f}s)")
            return True

        except Exception as e:
            logger.error(f"Report generation failed: {e}")
            return False

    def run_full_pipeline(self) -> bool:
        """Execute full pipeline or skip to report generation."""
        logger.info("\n" + "=" * 60)
        logger.info("DISASTER PIPELINE: 2015 Nepal vs 2025 Myanmar")
        logger.info(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        logger.info("=" * 60)

        if self.report_only:
            logger.info("Report-only mode")
            return self.step_4_generate_report()

        steps = [
            ("Scraping", self.step_1_scrape_data),
            ("NLP Analysis", self.step_2_nlp_pipeline),
            ("Insights", self.step_3_comparative_insights),
            ("Report", self.step_4_generate_report),
        ]

        for step_name, step_func in steps:
            try:
                success = step_func()
                if not success:
                    logger.error(f"Pipeline failed at {step_name}")
                    return False
            except KeyboardInterrupt:
                logger.warning("Pipeline interrupted")
                return False

        logger.info("\n" + "=" * 60)
        logger.info("PIPELINE COMPLETED")
        logger.info(f"Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        logger.info(f"Output: {self.output_dir.absolute()}")
        logger.info("=" * 60 + "\n")

        return True


def main():
    """Parse CLI arguments and run pipeline."""
    parser = argparse.ArgumentParser(
        description="Disaster analysis pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Examples:\n"
               "  python main.py\n"
               "  python main.py --skip-scraper\n"
               "  python main.py --report-only --verbose"
    )

    parser.add_argument("--skip-scraper", action="store_true",
                        help="Skip scraping, use existing data")
    parser.add_argument("--report-only", action="store_true",
                        help="Generate report only")
    parser.add_argument("--verbose", action="store_true",
                        help="Enable debug logging")
    parser.add_argument("--data-dir", default="data",
                        help="Data directory (default: data)")
    parser.add_argument("--output-dir", default="output",
                        help="Output directory (default: output)")

    args = parser.parse_args()

    pipeline = DisasterPipeline(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        skip_scraper=args.skip_scraper,
        report_only=args.report_only,
        verbose=args.verbose
    )

    success = pipeline.run_full_pipeline()
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
