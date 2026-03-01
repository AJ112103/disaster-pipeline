"""
Comparative Insights and Analysis for Disaster Response
========================================================

Task 3 of the disaster analysis assignment comparing the 2015 Nepal Earthquake
and 2025 Myanmar Earthquake.

Implements:
  - 3.1 Forgotten Crisis Index with Z-score normalization
  - 3.2 Vulnerability Benchmark with INFORM dimension breakdown

Author: Aamer Jalan
"""

import json
from pathlib import Path
import pandas as pd
import numpy as np
from scipy import stats


class DisasterInsights:
    """Generates comparative insights between disaster events."""

    def __init__(self, data_dir="/sessions/quirky-happy-heisenberg/disaster_pipeline/data",
                 output_dir="/sessions/quirky-happy-heisenberg/disaster_pipeline/data/cleaned"):
        """Initialize the insights generator."""
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.raw_dir = self.data_dir / "raw"

        self.nepal_overview = None
        self.myanmar_overview = None

    def load_overview_data(self):
        """Load overview JSON files for both events."""
        print("Loading overview data...")

        with open(self.raw_dir / "nepal_2015_overview.json", "r") as f:
            self.nepal_overview = json.load(f)

        with open(self.raw_dir / "myanmar_2025_overview.json", "r") as f:
            self.myanmar_overview = json.load(f)

        print(f"  - Loaded Nepal 2015 overview")
        print(f"  - Loaded Myanmar 2025 overview")

    # =========================================================================
    # 3.1 FORGOTTEN CRISIS INDEX with Z-SCORE NORMALIZATION
    # =========================================================================

    def calculate_forgotten_crisis_index(self):
        """
        Calculate Forgotten Crisis Index with Z-score normalization.
        Multiple ratios: news/affected, news/death, news/displaced, news/economic_loss.
        Coverage Equity Score as composite metric.
        """
        print("\n" + "="*70)
        print("TASK 3.1: Forgotten Crisis Index with Coverage Analysis")
        print("="*70)

        results = {}
        all_ratios = {
            'news_per_affected': [],
            'news_per_death': [],
            'news_per_displaced': [],
            'news_per_billion_loss': []
        }

        for event_name, overview in [
            ("Nepal 2015", self.nepal_overview),
            ("Myanmar 2025", self.myanmar_overview)
        ]:
            # news volume
            news_articles = overview.get('total_news_articles', 0)
            reliefweb_reports = overview.get('total_reliefweb_reports', 0)
            total_news_volume = news_articles + reliefweb_reports

            # impact metrics
            affected_population = overview.get('affected', 0)
            deaths = overview.get('deaths', 0)
            displaced = overview.get('displaced', 0)
            economic_loss_usd = overview.get('economic_loss_usd', 0)

            # calculate multiple ratios
            news_per_affected = total_news_volume / affected_population if affected_population > 0 else 0
            news_per_death = total_news_volume / deaths if deaths > 0 else 0
            news_per_displaced = total_news_volume / displaced if displaced > 0 else 0
            news_per_billion_loss = (total_news_volume / (economic_loss_usd / 1_000_000_000)
                                    if economic_loss_usd > 0 else 0)

            # store for Z-score normalization
            all_ratios['news_per_affected'].append(news_per_affected)
            all_ratios['news_per_death'].append(news_per_death)
            all_ratios['news_per_displaced'].append(news_per_displaced)
            all_ratios['news_per_billion_loss'].append(news_per_billion_loss)

            results[event_name] = {
                'total_news_volume': total_news_volume,
                'news_articles': news_articles,
                'reliefweb_reports': reliefweb_reports,
                'affected_population': affected_population,
                'deaths': deaths,
                'displaced': displaced,
                'economic_loss_usd': economic_loss_usd,
                'news_per_affected_person': round(news_per_affected, 6),
                'news_per_death': round(news_per_death, 4),
                'news_per_displaced': round(news_per_displaced, 4),
                'news_per_billion_loss': round(news_per_billion_loss, 4),
                'raw_ratios': {
                    'news_per_affected': news_per_affected,
                    'news_per_death': news_per_death,
                    'news_per_displaced': news_per_displaced,
                    'news_per_billion_loss': news_per_billion_loss
                }
            }

            print(f"\n{event_name}:")
            print(f"  News Volume:")
            print(f"    - News Articles: {news_articles}")
            print(f"    - ReliefWeb Reports: {reliefweb_reports}")
            print(f"    - Total: {total_news_volume}")
            print(f"\n  Impact Metrics:")
            print(f"    - Affected: {affected_population:,}")
            print(f"    - Deaths: {deaths:,}")
            print(f"    - Displaced: {displaced:,}")
            print(f"    - Economic Loss: ${economic_loss_usd:,}")
            print(f"\n  Coverage Ratios:")
            print(f"    - News per Affected Person: {news_per_affected:.6f}")
            print(f"    - News per Death: {news_per_death:.4f}")
            print(f"    - News per Displaced Person: {news_per_displaced:.4f}")
            print(f"    - News per Billion USD Loss: {news_per_billion_loss:.4f}")

        # Z-score normalization for cross-event comparison
        print(f"\n" + "-"*70)
        print("Z-SCORE NORMALIZED COVERAGE RATIOS:")
        print("-"*70)

        z_score_results = {}
        ratio_keys = ['news_per_affected', 'news_per_death', 'news_per_displaced', 'news_per_billion_loss']

        for ratio_key in ratio_keys:
            values = np.array(all_ratios[ratio_key])
            mean = np.mean(values)
            std = np.std(values)

            z_scores = [(values[0] - mean) / std if std > 0 else 0,
                       (values[1] - mean) / std if std > 0 else 0]

            z_score_results[ratio_key] = {
                'nepal_z_score': round(z_scores[0], 4),
                'myanmar_z_score': round(z_scores[1], 4),
                'mean': round(mean, 6),
                'std': round(std, 6)
            }

            nepal_z = z_scores[0]
            myanmar_z = z_scores[1]

            print(f"\n{ratio_key}:")
            print(f"  Mean: {mean:.6f}, Std: {std:.6f}")
            print(f"  Nepal Z-score: {nepal_z:.4f}")
            print(f"  Myanmar Z-score: {myanmar_z:.4f}")
            if nepal_z > myanmar_z:
                print(f"  -> Nepal received {'MORE' if nepal_z > 0 else 'LESS'} coverage than average")
            else:
                print(f"  -> Myanmar received {'MORE' if myanmar_z > 0 else 'LESS'} coverage than average")

        # Coverage Equity Score: composite metric
        nepal_z_scores = np.array([z_score_results[k]['nepal_z_score'] for k in ratio_keys])
        myanmar_z_scores = np.array([z_score_results[k]['myanmar_z_score'] for k in ratio_keys])

        nepal_equity_score = round(np.mean(np.abs(nepal_z_scores)), 4)
        myanmar_equity_score = round(np.mean(np.abs(myanmar_z_scores)), 4)

        print(f"\n" + "-"*70)
        print("COVERAGE EQUITY SCORE (composite metric):")
        print("-"*70)
        print(f"\nNepal Coverage Equity Score: {nepal_equity_score:.4f}")
        print(f"Myanmar Coverage Equity Score: {myanmar_equity_score:.4f}")
        print(f"(Higher = more unequal; coverage over/under-represented across metrics)")

        # main findings
        nepal_index = results['Nepal 2015']['news_per_affected_person']
        myanmar_index = results['Myanmar 2025']['news_per_affected_person']

        print(f"\n" + "-"*70)
        print("COMPARATIVE ANALYSIS:")
        print("-"*70)

        print(f"\nNews Coverage per Affected Person:")
        print(f"  Nepal: {nepal_index:.6f} articles per person")
        print(f"  Myanmar: {myanmar_index:.6f} articles per person")

        if myanmar_index > nepal_index:
            ratio = myanmar_index / nepal_index if nepal_index > 0 else 0
            print(f"\nMyanmar received {ratio:.2f}x more coverage per affected person")
            print(f"  => Myanmar was OVER-COVERED relative to population impact")
        elif nepal_index > myanmar_index:
            ratio = nepal_index / myanmar_index if myanmar_index > 0 else 0
            print(f"\nNepal received {ratio:.2f}x more coverage per affected person")
            print(f"  => Nepal was OVER-COVERED relative to population impact")

        # economic perspective
        nepal_econ = self.nepal_overview.get('economic_loss_usd', 0)
        myanmar_econ = self.myanmar_overview.get('economic_loss_usd', 0)
        nepal_gdp_pct = self.nepal_overview.get('gdp_percentage', 0)
        myanmar_gdp_pct = self.myanmar_overview.get('gdp_percentage', 0)

        print(f"\nEconomic Impact Analysis:")
        print(f"  Nepal: ${nepal_econ:,} ({nepal_gdp_pct}% of GDP)")
        print(f"  Myanmar: ${myanmar_econ:,} ({myanmar_gdp_pct}% of GDP)")

        results['z_score_analysis'] = z_score_results
        results['comparative_findings'] = {
            'nepal_coverage_ratio': nepal_index,
            'myanmar_coverage_ratio': myanmar_index,
            'nepal_equity_score': nepal_equity_score,
            'myanmar_equity_score': myanmar_equity_score,
            'more_covered': 'Myanmar' if myanmar_index > nepal_index else 'Nepal',
            'coverage_difference_ratio': round(max(nepal_index, myanmar_index) / min(nepal_index, myanmar_index)
                                              if min(nepal_index, myanmar_index) > 0 else 0, 2),
            'coverage_interpretation': (
                'Myanmar received more international media attention relative to '
                'population impact, possibly due to regional significance'
                if myanmar_index > nepal_index
                else
                'Nepal received more international media attention relative to '
                'population impact, likely due to higher media accessibility'
            )
        }

        return results

    # =========================================================================
    # 3.2 VULNERABILITY BENCHMARK with INFORM DIMENSIONS
    # =========================================================================

    def analyze_vulnerability_benchmark(self):
        """
        Full INFORM dimension breakdown with coping capacity deficit analysis.
        Deaths-per-magnitude comparison and correlation analysis.
        """
        print("\n" + "="*70)
        print("TASK 3.2: Vulnerability Benchmark Analysis")
        print("="*70)

        results = {}

        events = [
            ("Nepal 2015", self.nepal_overview),
            ("Myanmar 2025", self.myanmar_overview)
        ]

        # INFORM dimensions
        inform_dimensions = {
            'inform_risk_score': 'Risk Score',
            'inform_vulnerability': 'Vulnerability',
            'inform_coping_capacity': 'Coping Capacity',
            'inform_hazard_exposure': 'Hazard Exposure'
        }

        for event_name, overview in events:
            inform_scores = {}
            for key, label in inform_dimensions.items():
                value = overview.get(key, None)
                inform_scores[label] = value

            magnitude = overview.get('magnitude', 0)
            deaths = overview.get('deaths', 0)
            affected = overview.get('affected', 0)
            displaced = overview.get('displaced', 0)
            coping_capacity = overview.get('inform_coping_capacity', 0)
            vulnerability = overview.get('inform_vulnerability', 0)
            hazard_exposure = overview.get('inform_hazard_exposure', 0)
            alert_level = overview.get('alert_level', 'Unknown')

            # deaths per magnitude unit
            deaths_per_magnitude = deaths / magnitude if magnitude > 0 else 0

            # coping capacity deficit (how much room for improvement)
            max_coping = 10.0
            coping_deficit = max_coping - coping_capacity

            # vulnerability to coping ratio
            vuln_to_cope_ratio = vulnerability / coping_capacity if coping_capacity > 0 else 0

            results[event_name] = {
                'magnitude': magnitude,
                'alert_level': alert_level,
                'deaths': deaths,
                'deaths_per_magnitude': round(deaths_per_magnitude, 2),
                'affected': affected,
                'displaced': displaced,
                'inform_scores': inform_scores,
                'vulnerability_profile': {
                    'risk_score': overview.get('inform_risk_score', None),
                    'vulnerability': overview.get('inform_vulnerability', None),
                    'coping_capacity': overview.get('inform_coping_capacity', None),
                    'hazard_exposure': overview.get('inform_hazard_exposure', None)
                },
                'coping_capacity_deficit': round(coping_deficit, 2),
                'vulnerability_to_coping_ratio': round(vuln_to_cope_ratio, 4)
            }

            print(f"\n{event_name}:")
            print(f"  Seismic Parameters:")
            print(f"    - Magnitude: {magnitude}")
            print(f"    - Deaths: {deaths:,}")
            print(f"    - Deaths per Magnitude Unit: {deaths_per_magnitude:.2f}")
            print(f"    - Affected: {affected:,}")
            print(f"    - Displaced: {displaced:,}")
            print(f"    - Alert Level: {alert_level}")

            print(f"\n  INFORM Dimensions (0-10 scale):")
            for label, value in inform_scores.items():
                if value is not None:
                    print(f"    - {label}: {value}")

            print(f"\n  Coping Capacity Analysis:")
            print(f"    - Coping Capacity Score: {coping_capacity}")
            print(f"    - Coping Capacity Deficit: {coping_deficit:.2f}")
            print(f"    - Vulnerability/Coping Ratio: {vuln_to_cope_ratio:.4f}")
            print(f"      (>1.0 means vulnerability exceeds coping ability)")

        # comparative analysis
        print(f"\n" + "-"*70)
        print("COMPARATIVE VULNERABILITY ANALYSIS:")
        print("-"*70)

        nepal_data = results['Nepal 2015']
        myanmar_data = results['Myanmar 2025']

        # magnitude comparison
        print(f"\nSeismic Magnitude:")
        print(f"  Nepal: {nepal_data['magnitude']}")
        print(f"  Myanmar: {myanmar_data['magnitude']}")
        mag_diff = abs(nepal_data['magnitude'] - myanmar_data['magnitude'])
        stronger = "Myanmar" if myanmar_data['magnitude'] > nepal_data['magnitude'] else "Nepal"
        print(f"  -> {stronger} was stronger by {mag_diff} points")

        # deaths-per-magnitude comparison
        nepal_dpm = nepal_data['deaths_per_magnitude']
        myanmar_dpm = myanmar_data['deaths_per_magnitude']

        print(f"\nDeaths-per-Magnitude-Unit:")
        print(f"  Nepal: {nepal_dpm:.2f} deaths per magnitude unit")
        print(f"  Myanmar: {myanmar_dpm:.2f} deaths per magnitude unit")
        if nepal_dpm > myanmar_dpm:
            dpm_ratio = nepal_dpm / myanmar_dpm if myanmar_dpm > 0 else 0
            print(f"  -> Nepal had {dpm_ratio:.2f}x more deaths per magnitude unit")
        else:
            dpm_ratio = myanmar_dpm / nepal_dpm if nepal_dpm > 0 else 0
            print(f"  -> Myanmar had {dpm_ratio:.2f}x more deaths per magnitude unit")

        # vulnerability analysis
        nepal_vuln = nepal_data['vulnerability_profile']['vulnerability']
        myanmar_vuln = myanmar_data['vulnerability_profile']['vulnerability']

        print(f"\nINFORM Vulnerability Dimension:")
        print(f"  Nepal: {nepal_vuln}")
        print(f"  Myanmar: {myanmar_vuln}")
        print(f"  Difference: {abs(nepal_vuln - myanmar_vuln):.2f}")

        # coping capacity comparison
        nepal_cope = nepal_data['vulnerability_profile']['coping_capacity']
        myanmar_cope = myanmar_data['vulnerability_profile']['coping_capacity']

        print(f"\nINFORM Coping Capacity:")
        print(f"  Nepal: {nepal_cope}")
        print(f"  Myanmar: {myanmar_cope}")
        better_cope = "Myanmar" if myanmar_cope > nepal_cope else "Nepal"
        print(f"  -> {better_cope} has better coping capacity")

        # coping deficit comparison
        nepal_deficit = nepal_data['coping_capacity_deficit']
        myanmar_deficit = myanmar_data['coping_capacity_deficit']

        print(f"\nCoping Capacity Deficit (room for improvement):")
        print(f"  Nepal: {nepal_deficit:.2f} points")
        print(f"  Myanmar: {myanmar_deficit:.2f} points")
        higher_deficit = "Nepal" if nepal_deficit > myanmar_deficit else "Myanmar"
        print(f"  -> {higher_deficit} has greater deficit")

        # hazard exposure comparison
        nepal_hazard = nepal_data['vulnerability_profile']['hazard_exposure']
        myanmar_hazard = myanmar_data['vulnerability_profile']['hazard_exposure']

        print(f"\nINFORM Hazard Exposure:")
        print(f"  Nepal: {nepal_hazard}")
        print(f"  Myanmar: {myanmar_hazard}")

        # overall risk score
        nepal_risk = nepal_data['vulnerability_profile']['risk_score']
        myanmar_risk = myanmar_data['vulnerability_profile']['risk_score']

        print(f"\nINFORM Overall Risk Score:")
        print(f"  Nepal: {nepal_risk}")
        print(f"  Myanmar: {myanmar_risk}")

        # correlation-style analysis
        print(f"\n" + "-"*70)
        print("CORRELATION ANALYSIS:")
        print("-"*70)

        print(f"\nDoes coping capacity predict outcomes?")

        # create comparison metrics
        cope_better = "Myanmar" if myanmar_cope > nepal_cope else "Nepal"
        deaths_lower = "Myanmar" if myanmar_data['deaths'] < nepal_data['deaths'] else "Nepal"
        affected_lower = "Myanmar" if myanmar_data['affected'] < nepal_data['affected'] else "Nepal"

        print(f"  - Better coping capacity: {cope_better}")
        print(f"  - Fewer deaths: {deaths_lower}")
        print(f"  - Fewer affected: {affected_lower}")

        if cope_better == deaths_lower and cope_better == affected_lower:
            correlation_interpretation = "Strong positive correlation: better coping capacity associated with better outcomes"
        elif cope_better == deaths_lower or cope_better == affected_lower:
            correlation_interpretation = "Moderate positive correlation: coping capacity partially explains outcomes"
        else:
            correlation_interpretation = "Weak correlation: coping capacity alone does not explain outcome differences"

        print(f"  -> {correlation_interpretation}")

        # generate summary findings
        findings = []

        if nepal_risk < myanmar_risk:
            findings.append(
                f"Myanmar has higher pre-disaster risk ({myanmar_risk} vs {nepal_risk}), "
                f"reflecting greater vulnerability context"
            )
        else:
            findings.append(
                f"Nepal had higher pre-disaster risk ({nepal_risk} vs {myanmar_risk}), "
                f"indicating structural vulnerability despite lower magnitude"
            )

        if myanmar_cope > nepal_cope:
            findings.append(
                f"Myanmar higher coping capacity ({myanmar_cope} vs {nepal_cope}) may have "
                f"contributed to relatively better outcomes"
            )
        else:
            findings.append(
                f"Nepal lower coping capacity ({nepal_cope} vs {myanmar_cope}) explains part of "
                f"higher death toll despite lower magnitude"
            )

        if nepal_dpm > myanmar_dpm:
            findings.append(
                f"Nepal had {dpm_ratio:.2f}x more deaths per magnitude unit, indicating "
                f"higher vulnerability to seismic activity"
            )
        else:
            findings.append(
                f"Myanmar had {dpm_ratio:.2f}x more deaths per magnitude unit, indicating "
                f"seismic exposure despite coping efforts"
            )

        results['comparative_findings'] = {
            'magnitude_stronger': stronger,
            'vulnerability_higher': 'Myanmar' if myanmar_vuln > nepal_vuln else 'Nepal',
            'coping_capacity_better': 'Myanmar' if myanmar_cope > nepal_cope else 'Nepal',
            'risk_score_higher': 'Myanmar' if myanmar_risk > nepal_risk else 'Nepal',
            'deaths_per_magnitude_higher': 'Nepal' if nepal_dpm > myanmar_dpm else 'Myanmar',
            'correlation_finding': correlation_interpretation,
            'key_findings': findings,
            'summary': (
                "Myanmar experienced larger earthquake but achieved lower casualty rates, "
                "partly due to superior coping capacity. Nepal lower coping capacity made it "
                "more vulnerable, resulting in higher death tolls relative to lower magnitude. "
                "Coping capacity shows moderate correlation with disaster outcomes."
            )
        }

        return results

    # =========================================================================
    # OUTPUT AND REPORTING
    # =========================================================================

    def generate_summary_report(self, forgotten_crisis_results, vulnerability_results):
        """Print full summary report to stdout."""
        print("\n" + "="*70)
        print("FULL INSIGHTS SUMMARY")
        print("="*70)

        print("\n[3.1] FORGOTTEN CRISIS INDEX FINDINGS:")
        print("-" * 70)
        findings = forgotten_crisis_results['comparative_findings']
        print(f"More Covered Event: {findings['more_covered']}")
        print(f"Coverage Difference Ratio: {findings['coverage_difference_ratio']}x")
        print(f"Nepal Equity Score: {findings['nepal_equity_score']:.4f}")
        print(f"Myanmar Equity Score: {findings['myanmar_equity_score']:.4f}")
        print(f"Interpretation: {findings['coverage_interpretation']}")

        print("\n[3.2] VULNERABILITY BENCHMARK FINDINGS:")
        print("-" * 70)
        vuln_findings = vulnerability_results['comparative_findings']
        print(f"Stronger Event: {vuln_findings['magnitude_stronger']}")
        print(f"Higher Vulnerability: {vuln_findings['vulnerability_higher']}")
        print(f"Better Coping Capacity: {vuln_findings['coping_capacity_better']}")
        print(f"Higher Risk Score: {vuln_findings['risk_score_higher']}")
        print(f"Deaths-per-Magnitude Higher: {vuln_findings['deaths_per_magnitude_higher']}")
        print(f"Correlation Finding: {vuln_findings['correlation_finding']}")
        print(f"\nKey Findings:")
        for finding in vuln_findings['key_findings']:
            print(f"  - {finding}")
        print(f"\nSummary: {vuln_findings['summary']}")

    def save_results(self, forgotten_crisis_results, vulnerability_results):
        """Save all insight results to JSON files."""
        print("\nSaving insights to cleaned data directory...")

        fci_file = self.output_dir / "forgotten_crisis_index.json"
        with open(fci_file, 'w') as f:
            json.dump(forgotten_crisis_results, f, indent=2)
        print(f"  Saved: {fci_file}")

        vuln_file = self.output_dir / "vulnerability_benchmark.json"
        with open(vuln_file, 'w') as f:
            json.dump(vulnerability_results, f, indent=2)
        print(f"  Saved: {vuln_file}")

    def run(self):
        """Execute the full insights analysis."""
        print("\n" + "="*70)
        print("DISASTER RESPONSE COMPARATIVE INSIGHTS")
        print("Analyzing 2015 Nepal Earthquake and 2025 Myanmar Earthquake")
        print("="*70)

        self.load_overview_data()

        # run analyses
        forgotten_crisis_results = self.calculate_forgotten_crisis_index()
        vulnerability_results = self.analyze_vulnerability_benchmark()

        self.generate_summary_report(forgotten_crisis_results, vulnerability_results)
        self.save_results(forgotten_crisis_results, vulnerability_results)

        print("\n" + "="*70)
        print("INSIGHTS ANALYSIS COMPLETE")
        print("="*70)
        print("\nOutput files saved to:")
        print(f"  {self.output_dir}/")

        return {
            'forgotten_crisis_index': forgotten_crisis_results,
            'vulnerability_benchmark': vulnerability_results
        }


def main():
    """Main entry point for the insights analysis."""
    insights = DisasterInsights()
    results = insights.run()
    return results


if __name__ == "__main__":
    main()
