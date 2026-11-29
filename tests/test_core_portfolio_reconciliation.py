from app.config import Config
from services import core_ig_qs, core_portfolio_reconciliation as r


def test_user_reference_matches_active_22_targets_without_normalization():
    cfg = Config(load_env=False)
    installed = {t: value['target'] for t, value in core_ig_qs.validate(cfg).items()}
    assert installed == r.REFERENCE_TARGETS
    assert sum(installed.values()) == 100


def test_absent_legacy_target_is_not_an_explicit_zero_weight():
    targets = core_ig_qs.validate(Config(load_env=False))
    assert targets.get('AMKR') is None
    assert r.classification('AMKR', 'core', targets) == 'LEGACY_CORE_HOLDING'
    assert r.classification('RKLB', 'opportunity', targets) == 'OPPORTUNITY_POSITION'


def test_proxy_is_economic_mapping_not_security_renaming():
    targets = core_ig_qs.validate(Config(load_env=False))
    assert r.classification('GLD', 'core', targets) == 'PROXY_HOLDING'
    assert 'GLD' not in targets and targets['GLDM']['target'] == 6
    assert core_ig_qs.EXPOSURE_PROXIES == {'GLD': 'GLDM'}


def test_approved_ivv_is_not_its_retired_zero_sector_target():
    cfg = Config(load_env=False)
    assert cfg.strategy['target_allocations']['broad_index'] == 0
    assert core_ig_qs.validate(cfg)['IVV']['target'] == 6
    assert r.classification('IVV', 'core', core_ig_qs.validate(cfg)) == 'APPROVED_STRATEGIC_ASSET'
