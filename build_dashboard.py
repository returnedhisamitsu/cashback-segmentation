"""Embed aggregate pipeline results into a standalone dashboard."""
import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent


def build(results, output):
    def read(name):
        return pd.read_csv(results / (name + '.csv'), sep=';')

    def records(frame, cols):
        return json.loads(frame[cols].round(5).to_json(orient='records', force_ascii=False))

    r = read('04_segment_profiles')
    categories = read('02_category_economics')
    organic = read('02_client_month_category')
    labels = read('04_client_segments')
    organic = organic[organic.month.str.startswith('2024')].merge(labels, on='user_id')
    spend = (organic.groupby(['segment', 'category_id']).spend_rub.sum() / 12).rename('monthly').reset_index()
    offers = read('05_selected_offers')
    candidates = read('05_all_candidates')
    group = read('03_campaign_groups')
    noise = read('05_bootstrap_profit')
    descriptions = read('04_segment_descriptions')
    strategy = read('05_strategy_comparison')
    payload = dict(
        summary=json.loads((results / 'summary.json').read_text(encoding='utf-8')),
        categories=records(categories, ['category_id', 'name', 'eligible', 'm_c', 'r_max_pct']),
        segments=records(r, ['segment', 'clients', 'monthly_spend', 'monthly_purchases', 'spend_cv']),
        descriptions=records(descriptions, ['segment', 'description', 'detail']),
        noise=records(noise, ['segment', 'category_id', 'rate_pct', 'estimate', 'positive_share',
                              'profit_p05', 'profit_p95']),
        strategy=records(strategy, ['strategy', 'nominal_cost', 'within_budget', 'forecast_profit']),
        spend=records(spend, ['segment', 'category_id', 'monthly']),
        offers=records(offers, ['segment', 'category_id', 'rate_pct', 'clients', 'nominal_cost',
                                'bank_profit', 'incremental_turnover', 'forecast_cashback']),
        candidates=records(candidates, ['segment', 'category_id', 'rate_pct', 'n', 'months',
                                        'incremental_revenue', 'forecast_cashback', 'bank_profit',
                                        'weighted_score', 'clean_s0', 'candidate_ok']),
        groups=records(group, ['segment', 'category_id', 'rate_pct', 'month', 'n', 'mean_net',
                               'mean_delta', 'zeros']),
    )
    source = (ROOT / 'src' / 'dashboard.template.html').read_text(encoding='utf-8')
    embedded = json.dumps(payload, ensure_ascii=False, separators=(',', ':')).replace('<', '\\u003c')
    output.write_text(source.replace('__DASHBOARD_DATA__', embedded), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=ROOT / 'results')
    parser.add_argument('--output', type=Path, default=ROOT / 'dashboard.html')
    args = parser.parse_args()
    build(args.results, args.output)
