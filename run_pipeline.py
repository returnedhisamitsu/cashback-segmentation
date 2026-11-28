"""Run the CashBack case on the organizer's extracted data."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.data import aggregate, load, profile
from src.diagnostics import bootstrap_offers, cluster_stability, compare_policies, describe_segments
from src.model import campaign_panel, candidates, effects, features, fit, optimize, segmentations, validate


def run(data, out, skip_checker):
    out.mkdir(parents=True, exist_ok=True)

    def save(frame, name, index=False):
        frame.to_csv(out / (name + '.csv'), sep=';', index=index, encoding='utf-8')

    users, cards, cats, offers, mcc, rules = load(data)
    tx, nominal, audit = aggregate(data, users, cats, mcc, rules)
    profiles, profile_audit = profile(users, cards, rules['months']['history_free'][1])
    f = features(tx, profiles, cats.category_id)
    labels_all, silhouette = segmentations(f, profiles)
    eligible = cats.loc[cats.eligible.eq(1), 'category_id']
    panel = campaign_panel(tx, offers, profiles.index, eligible, rules)
    validation = validate(panel, labels_all, silhouette)
    # Prefer a multi-segment model with the lowest temporal RMSE among KMeans options.
    # Pooled and bank segment results are retained as benchmarks.
    choice = validation[validation.method.str.startswith('KMeans')].sort_values('rmse_rub').iloc[0].method
    labels = labels_all[choice].rename('segment')
    limit = rules['max_categories_per_client_month']
    horizon = rules['evaluation_horizon_months']
    budget = nominal.nominal_s0.sum() * rules['budget_share_of_organic_spend'] * horizon
    options = candidates(panel, labels, tx, nominal, cats, rules)
    selected = optimize(options, budget, limit)
    keys = ['segment', 'category_id', 'rate_pct']
    sub = (labels.reset_index().merge(selected[keys], on='segment')
           [['user_id', 'category_id', 'rate_pct']].sort_values(['user_id', 'category_id']))
    assert list(sub.columns) == ['user_id', 'category_id', 'rate_pct']
    assert not sub.duplicated(['user_id', 'category_id']).any()
    assert sub.groupby('user_id').size().le(limit).all()
    assert selected.nominal_cost.sum() <= budget + 1e-6
    bundles = sub.groupby('user_id').apply(
        lambda x: tuple(zip(x.category_id, x.rate_pct)), include_groups=False
    ).rename('bundle')
    for segment, memberships in labels.groupby(labels):
        expected = selected[selected.segment.eq(segment)].sort_values('category_id')
        expected_tuple = tuple(zip(expected.category_id, expected.rate_pct))
        assert all(bundles.get(user_id, ()) == expected_tuple for user_id in memberships.index)
    save(sub, 'submission')
    save(options, '05_all_candidates')
    save(selected, '05_selected_offers')
    save(validation, '04_model_comparison')
    save(labels.reset_index(), '04_client_segments')
    save(f, '03_organic_features_2024', True)
    split = offers.groupby(['month', 'category_id', 'rate_pct']).size().rename('assignments').reset_index()
    save(split, '02_campaign_assignments')
    save(tx, '02_client_month_category')
    save(profiles, '02_client_profiles', True)
    save(profile_audit, '02_profile_quality')
    category_econ = cats.copy()
    category_econ['margin_at_1pct_pp'] = (100 * category_econ.m_c - 1).where(category_econ.eligible.eq(1))
    category_econ['margin_at_max_pp'] = (100 * category_econ.m_c - category_econ.r_max_pct).where(category_econ.eligible.eq(1))
    save(category_econ, '02_category_economics')
    save(nominal, '02_nominal_budget_base')
    profiles_with_segments = profiles.join(labels.rename('model_segment'))
    save(profiles_with_segments.groupby('segment').agg(
        clients=('gender', 'size'), median_income=('income_rub_year', 'median'),
        median_debt=('total_debt_rub', 'median'), median_credit_score=('credit_score', 'median'),
        median_cards=('num_cards', 'median')).reset_index(), '02_bank_segments')
    summary = f.assign(segment=labels).groupby('segment').mean().join(labels.value_counts().rename('clients'))
    summary['median_income'] = profiles.income_rub_year.groupby(labels).median()
    summary['median_debt'] = profiles.total_debt_rub.groupby(labels).median()
    summary['car_share'] = profiles.has_car.groupby(labels).mean()
    save(summary.reset_index(), '04_segment_profiles')
    save(describe_segments(summary, cats), '04_segment_descriptions')
    campaign = panel.assign(segment=panel.user_id.map(labels))
    means = (campaign.groupby(keys + ['month']).agg(n=('user_id', 'size'), mean_net=('net', 'mean'),
                                          mean_prior=('prior', 'mean'), mean_delta=('delta', 'mean'),
                                          zeros=('net', lambda x: x.eq(0).sum())).reset_index())
    save(means, '03_campaign_groups')
    save(fit(campaign), '03_uplift')
    save(effects(panel), '03_uplift_pooled')
    balance = (campaign.assign(has_offer=campaign.rate_pct.gt(0)).groupby(['month', 'category_id', 'has_offer'])
               .agg(n=('user_id', 'size'), mean_prior=('prior', 'mean'), sd_prior=('prior', 'std'),
                    zero_net=('net', lambda x: x.eq(0).sum())).reset_index())
    save(balance, '03_campaign_balance')

    train = panel[panel.month.lt('2025-07')]
    holdout = panel[panel.month.ge('2025-07')].assign(segment=lambda x: x.user_id.map(labels))
    trained_policy = optimize(candidates(train, labels, tx, nominal, cats, rules), budget, limit)
    test_cells = fit(holdout)
    retro = trained_policy.merge(test_cells[keys + ['raw_uplift', 'n']].rename(columns={'n': 'test_n', 'raw_uplift': 'test_raw_uplift'}),
                                 on=keys, how='left')
    retro['holdout_profit_rub'] = (
        retro.test_raw_uplift * retro.clients * horizon * retro.m_c
        - (retro.clean_s0 * horizon + retro.test_raw_uplift * retro.clients * horizon).clip(lower=0)
        * retro.rate_pct / 100)
    save(retro, '05_policy_holdout')
    stability, per_segment = cluster_stability(f, profiles, labels_all)
    save(stability, '04_cluster_stability')
    save(per_segment, '04_segment_stability')
    noise, rate_curve = bootstrap_offers(panel, labels, options, selected, horizon)
    save(noise, '05_bootstrap_profit')
    save(rate_curve, '05_bootstrap_rate_curve')
    holdout_options = candidates(holdout, labels, tx, nominal, cats, rules)
    strategy, strategy_detail = compare_policies(options, selected, trained_policy,
                                                 holdout_options, budget, limit)
    save(strategy, '05_strategy_comparison')
    save(strategy_detail, '05_strategy_holdout_detail')

    meta = dict(**audit, clients=len(users), cards=len(cards), historical_offers=len(offers),
                eligible_categories=int(cats.eligible.sum()), panel_rows=len(panel),
                panel_zero_rows=int(panel.net.eq(0).sum()),
                no_history=int(f.monthly_spend.eq(0).sum()),
                organic_spend_quarter=nominal.nominal_s0.sum() * horizon,
                selected_method=choice, budget=budget, cost=selected.nominal_cost.sum(),
                forecast_cashback=selected.forecast_cashback.sum(),
                bank_profit=selected.bank_profit.sum(),
                incremental_turnover=selected.incremental_turnover.sum(),
                incremental_revenue=selected.incremental_revenue.sum(),
                weighted_score=selected.weighted_score.sum(),
                selected_offers=len(selected), potential_offers=int(options.candidate_ok.sum()),
                covered=int(sub.user_id.nunique()), submission_rows=len(sub),
                holdout_policy_offers=len(retro),
                holdout_evaluated=int(retro.test_raw_uplift.notna().sum()),
                holdout_profit=retro.holdout_profit_rub.sum(),
                data_2024_cashback=float(tx.loc[tx.month.str.startswith('2024'), 'cashback_rub'].sum()),
                historical_cashback=float(tx.loc[tx.month.str.startswith('2025'), 'cashback_rub'].sum()))
    (out / 'summary.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding='utf-8')
    if not skip_checker:
        result = subprocess.run([sys.executable, str(data / 'check_submission.py'),
                                 str(out / 'submission.csv'), '--data', str(data)],
                                check=True, capture_output=True, text=True, encoding='utf-8',
                                env={**os.environ, 'PYTHONIOENCODING': 'utf-8'})
        (out / '06_validation.txt').write_text(
            result.stdout + 'Одинаковые наборы внутри каждого сегмента подтверждены собственной проверкой.\n',
            encoding='utf-8')
        print(result.stdout, end='')
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=Path('results'))
    parser.add_argument('--skip-checker', action='store_true')
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        run(args.data.resolve(), args.out.resolve(), args.skip_checker)
