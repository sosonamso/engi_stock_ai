"""Optional manual horizon studies. No account connections or daily writes."""
import json
import os
from pathlib import Path


def requested(mode):
    if mode not in (
        'leader_forms',
        'leader_stop_nuextend',
        'leader_stop_nushadow',
        'leader_stop_nusale',
        'leader_stop_nuroute',
        'leader_stop_nulimit',
        'leader_stop_refill',
        'leader_stop_rulecheck',
        'leader_stop_fitstops',
        'leader_stop_fitrules',
        'leader_stop_fittails',
        'leader_stop_fitparts',
        'leader_stop_fitalign',
        'leader_stop_exitstarts',
        'leader_stop_exitpaths',
        'leader_stop_seatclock',
        'leader_stop_fundcarry',
        'leader_stop_interruption',
        'leader_stop_nameseat',
        'leader_stop_fundmirror',
        'leader_stop_namepool',
        'leader_stop_nametest',
        'leader_stop_marketedge',
        'leader_stop_scoregap',
        'leader_stop_scorecombo',
        'leader_stop_scorebrake',
        'leader_stop_scorerisk',
        'leader_stop_scorematch',
        'leader_stop_scorejoint',
        'leader_stop_scorevintage',
        'leader_stop_scoreplace',
        'leader_stop_scoreguard',
        'leader_stop_pointdrift',
        'leader_stop_scorecash',
        'leader_stop_jumps',
        'leader_stop_contest',
        'leader_stop_breadthreset',
        'leader_stop_unscored',
        'leader_stop_tailcheck',
        'leader_stop_stoprisk',
        'leader_stop_reentry',
        'leader_stop_holdai',
        'leader_stop_holdreview',
        'leader_stop_volumes',
        'leader_stop_liquidity',
        'leader_stop_routing',
        'leader_stop_pulse',
        'leader_stop_inception',
        'leader_stop_deployment',
        'leader_stop_placebo',
        'leader_stop_attribution',
        'leader_stop_sizing',
        'leader_stop_timing',
        'leader_stop_clock',
        'leader_stop_friction',
        'leader_stop_capital',
        'leader_stop_display',
        'leader_stop_peers',
        'leader_stop_both',
        'leader_stop_tail',
        'leader_stop_prediction',
        'leader_stop_realization',
        'leader_stop_history',
        'leader_stop_router',
        'leader_stop_screen',
        'leader_stop_drift',
        'leader_stop_reversion',
        'leader_stop_opportunity',
        'leader_stop_geometry',
        'leader_stop_combination',
        'leader_stop_filings',
        'leader_stop_bplace',
        'leader_stop_supplement',
        'leader_stop_relative',
        'leader_stop_momentum',
        'leader_stop_breadth',
        'leader_stop_community',
        'leader_stop_books',
        'leader_stop_cup',
        'leader_multi_ink',
        'leader_multi_confirmation',
        'leader_multi_bridge',
        'leader_multi_rankimage',
        'leader_multi_market',
        'leader_multi_unseen',
        'leader_multi_detector',
        'leader_multi_classic',
        'leader_multi_universe',
        'leader_multi_pivotnet',
        'leader_multi_btrace',
        'leader_multi_dual',
        'leader_multi_slowpivot',
        'leader_multi_contour',
        'leader_multi_fusion',
        'leader_multi_bqueue',
        'leader_multi_breakvalue',
        'leader_multi_cupvalue',
        'leader_multi_cuptrades',
        'leader_multi_friday',
        'leader_multi_recognize',
        'leader_multi_vision',
        'leader_multi_formation',
        'leader_multi_horizon',
        'leader_multi_dip',
        'leader_multi_resolution',
        'leader_protect',
        'leader_repay',
        'leader_challenge',
        'leader_distance',
        'leader_earnings',
        'leader_paired',
        'leader_overlay',
        'leader_robust',
        'leader_explain',
        'leader_replica',
        'leader_trigger',
        'leader_industry',
        'leader_learn',
        'leader_risk',
        'choice', 'retest', 'transfer', 'market_mlp', 'duel', 'pullback_checkpoint', 'gate', 'check', 'calibration', 'stages', 'flow',
        'market_lstm', 'market_gru', 'market_cnn', 'chart', 'relative', 'net',
        'timing', 'screen', 'blend', 'stable', 'capacity', 'paired', 'audit',
        'prospect', 'review', 'vintage', 'overlap', 'episodes', 'control',
        'pairtime', 'volatility', 'downside', 'hybrid', 'mechanism',
    ):
        return False
    if os.environ.get('GITHUB_EVENT_NAME') != 'workflow_dispatch':
        return False
    args = json.loads(Path(os.environ['GITHUB_EVENT_PATH']).read_text()).get('inputs', {})
    return args.get('study') == mode and str(args.get('horizon')).lower() == 'true'


def run(db, mode):
    if mode == 'leader_stop_nuextend':
        from ..conditional.fills.nuextend import study
        return study(db)
    if mode == 'leader_stop_nushadow':
        from ..conditional.fills.nushadow import study
        return study(db)
    if mode == 'leader_stop_nusale':
        from ..conditional.fills.nusale import study
        return study(db)
    if mode == 'leader_stop_nuroute':
        from ..conditional.fills.nuroute import study
        return study(db)
    if mode == 'leader_stop_nulimit':
        from ..conditional.fills.nulimit import study
        return study(db)
    if mode == 'leader_stop_refill':
        from ..conditional.fills.refill import study
        return study(db)
    if mode == 'leader_stop_rulecheck':
        from ..conditional.fills.rulecheck import study
        return study(db)
    if mode == 'leader_stop_fitstops':
        from ..conditional.fills.fitstops import study
        return study(db)
    if mode == 'leader_stop_fitrules':
        from ..conditional.fills.fitrules import study
        return study(db)
    if mode == 'leader_stop_fittails':
        from ..conditional.fills.fittails import study
        return study(db)
    if mode == 'leader_stop_fitparts':
        from ..conditional.fills.fitparts import study
        return study(db)
    if mode == 'leader_stop_fitalign':
        from ..conditional.fills.fitalign import study
        return study(db)
    if mode == 'leader_stop_exitstarts':
        from ..conditional.fills.exitstarts import study
        return study(db)
    if mode == 'leader_stop_exitpaths':
        from ..conditional.fills.exitpaths import study
        return study(db)
    if mode == 'leader_stop_seatclock':
        from ..conditional.fills.seatclock import study
        return study(db)
    if mode == 'leader_stop_fundcarry':
        from ..conditional.fills.fundcarry import study
        return study(db)
    if mode == 'leader_stop_interruption':
        from ..conditional.fills.interruption import study
        return study(db)
    if mode == 'leader_stop_nameseat':
        from ..conditional.fills.nameseat import study
        return study(db)
    if mode == 'leader_stop_fundmirror':
        from ..conditional.fills.fundmirror import study
        return study(db)
    if mode == 'leader_stop_namepool':
        from ..conditional.fills.namepool import study
        return study(db)
    if mode == 'leader_stop_nametest':
        from ..conditional.fills.nametest import study
        return study(db)
    if mode == 'leader_stop_marketedge':
        from ..conditional.fills.marketedge import study
        return study(db)
    if mode == 'leader_stop_scoregap':
        from ..conditional.fills.scoregap import study
        return study(db)
    if mode == 'leader_stop_scorecombo':
        from ..conditional.fills.scorecombo import study
        return study(db)
    if mode == 'leader_stop_scorebrake':
        from ..conditional.fills.scorebrake import study
        return study(db)
    if mode == 'leader_stop_scorerisk':
        from ..conditional.fills.scorerisk import study
        return study(db)
    if mode == 'leader_stop_scorematch':
        from ..conditional.fills.scorematch import study
        return study(db)
    if mode == 'leader_stop_scorejoint':
        from ..conditional.fills.scorejoint import study
        return study(db)
    if mode == 'leader_stop_scorevintage':
        from ..conditional.fills.scorevintage import study
        return study(db)
    if mode == 'leader_stop_scoreplace':
        from ..conditional.fills.scoreplace import study
        return study(db)
    if mode == 'leader_stop_scoreguard':
        from ..conditional.fills.scoreguard import study
        return study(db)
    if mode == 'leader_stop_pointdrift':
        from ..conditional.fills.pointdrift import study
        return study(db)
    if mode == 'leader_stop_scorecash':
        from ..conditional.fills.scorecash import study
        return study(db)
    if mode == 'leader_stop_jumps':
        from ..conditional.fills.jumps import study
        return study(db)
    if mode == 'leader_stop_contest':
        from ..conditional.fills.contest import study
        return study(db)
    if mode == 'leader_stop_breadthreset':
        from ..conditional.fills.breadthreset import study
        return study(db)
    if mode == 'leader_stop_unscored':
        from ..conditional.fills.unscored import study
        return study(db)
    if mode == 'leader_stop_tailcheck':
        from ..conditional.fills.tailcheck import study
        return study(db)
    if mode == 'leader_stop_stoprisk':
        from ..conditional.fills.stoprisk import study
        return study(db)
    if mode == 'leader_stop_reentry':
        from ..conditional.fills.reentry import study
        return study(db)
    if mode == 'leader_stop_holdai':
        from ..conditional.fills.holdai import study
        return study(db)
    if mode == 'leader_stop_holdreview':
        from ..conditional.fills.holdreview import study
        return study(db)
    if mode == 'leader_stop_volumes':
        from ..conditional.fills.volumes import study
        return study(db)
    if mode == 'leader_stop_liquidity':
        from ..conditional.fills.liquidity import study
        return study(db)
    if mode == 'leader_stop_routing':
        from ..conditional.fills.routing import study
        return study(db)
    if mode == 'leader_stop_pulse':
        from ..conditional.fills.pulse import study
        return study(db)
    if mode == 'leader_stop_inception':
        from ..conditional.fills.inception import study
        return study(db)
    if mode == 'leader_stop_deployment':
        from ..conditional.fills.deployment import study
        return study(db)
    if mode == 'leader_stop_placebo':
        from ..conditional.fills.placebo import study
        return study(db)
    if mode == 'leader_stop_attribution':
        from ..conditional.fills.attribution import study
        return study(db)
    if mode == 'leader_stop_sizing':
        from ..conditional.fills.sizing import study
        return study(db)
    if mode == 'leader_stop_timing':
        from ..conditional.fills.timing import study
        return study(db)
    if mode == 'leader_stop_clock':
        from ..conditional.fills.clock import study
        return study(db)
    if mode == 'leader_stop_friction':
        from ..conditional.fills.friction import study
        return study(db)
    if mode == 'leader_stop_capital':
        from ..conditional.capital import study
        return study(db)
    if mode == 'leader_stop_display':
        from ..conditional.display import study
        return study(db)
    if mode == 'leader_stop_peers':
        from ..conditional.peers import study
        return study(db)
    if mode == 'leader_stop_both':
        from ..conditional.both import study
        return study(db)
    if mode == 'leader_stop_tail':
        from ..conditional.tail import study
        return study(db)
    if mode == 'leader_stop_prediction':
        from ..conditional.prediction import study
        return study(db)
    if mode == 'leader_stop_realization':
        from ..conditional.realization import study
        return study(db)
    if mode == 'leader_stop_history':
        from ..conditional.history import study
        return study(db)
    if mode == 'leader_stop_router':
        from ..conditional.router import study
        return study(db)
    if mode == 'leader_stop_screen':
        from ..conditional.screen import study
        return study(db)
    if mode == 'leader_stop_drift':
        from ..conditional.drift import study
        return study(db)
    if mode == 'leader_stop_reversion':
        from ..conditional.reversion import study
        return study(db)
    if mode == 'leader_stop_opportunity':
        from ..conditional.opportunity import study
        return study(db)
    if mode == 'leader_stop_geometry':
        from ..conditional.geometry import study
        return study(db)
    if mode == 'leader_stop_combination':
        from ..conditional.combination import study
        return study(db)
    if mode == 'leader_stop_filings':
        from ..conditional.filings import study
        return study(db)
    if mode == 'leader_stop_bplace':
        from ..conditional.bplace import study
        return study(db)
    if mode == 'leader_stop_supplement':
        from ..conditional.supplement import study
        return study(db)
    if mode == 'leader_stop_relative':
        from ..conditional.relative import study
        return study(db)
    if mode == 'leader_stop_momentum':
        from ..conditional.momentum import study
        return study(db)
    if mode == 'leader_stop_breadth':
        from ..conditional.breadth import study
        return study(db)
    if mode == 'leader_stop_community':
        from ..conditional.community import study
        return study(db)
    if mode == 'leader_stop_books':
        from ..conditional.books import study
        return study(db)
    if mode == 'leader_stop_cup':
        from ..conditional.cup import study
        return study(db)
    if mode == 'leader_multi_ink':
        from ..multiscale.ink import study
        return study(db)
    if mode == 'leader_multi_confirmation':
        from ..multiscale.confirmation import study
        return study(db)
    if mode == 'leader_multi_bridge':
        from ..multiscale.bridge import study
        return study(db)
    if mode == 'leader_multi_rankimage':
        from ..multiscale.rankimage import study
        return study(db)
    if mode == 'leader_multi_market':
        from ..multiscale.market import study
        return study(db)
    if mode == 'leader_multi_unseen':
        from ..multiscale.unseen import study
        return study(db)
    if mode == 'leader_multi_detector':
        from ..multiscale.detector import study
        return study(db)
    if mode == 'leader_multi_classic':
        from ..multiscale.classic import study
        return study(db)
    if mode == 'leader_multi_universe':
        from ..multiscale.universe import study
        return study(db)
    if mode == 'leader_multi_pivotnet':
        from ..multiscale.pivotnet import study
        return study(db)
    if mode == 'leader_multi_btrace':
        from ..multiscale.btrace import study
        return study(db)
    if mode == 'leader_multi_dual':
        from ..multiscale.dual import study
        return study(db)
    if mode == 'leader_multi_slowpivot':
        from ..multiscale.slowpivot import study
        return study(db)
    if mode == 'leader_multi_contour':
        from ..multiscale.contour import study
        return study(db)
    if mode == 'leader_multi_fusion':
        from ..multiscale.fusion import study
        return study(db)
    if mode == 'leader_multi_bqueue':
        from ..multiscale.bqueue import study
        return study(db)
    if mode == 'leader_multi_breakvalue':
        from ..multiscale.breakvalue import study
        return study(db)
    if mode == 'leader_multi_cupvalue':
        from ..multiscale.cupvalue import study
        return study(db)
    if mode == 'leader_multi_cuptrades':
        from ..multiscale.cuptrades import study
        return study(db)
    if mode == 'leader_multi_friday':
        from ..multiscale.friday import study
        return study(db)
    if mode == 'leader_multi_recognize':
        from ..multiscale.recognize import study
        return study(db)
    if mode == 'leader_multi_vision':
        from ..multiscale.vision import study
        return study(db)
    if mode == 'leader_multi_formation':
        from ..multiscale.formation import study
        return study(db)
    if mode == 'leader_multi_horizon':
        from ..multiscale.horizon import study
        return study(db)
    if mode == 'leader_multi_dip':
        from ..multiscale.dip import study
        return study(db)
    if mode == 'leader_multi_resolution':
        from ..multiscale.resolution import study
        return study(db)
    if mode == 'leader_protect':
        from ..lead.protect import study
        return study(db)
    if mode == 'leader_repay':
        from ..lead.repay import study
        return study(db)
    if mode == 'leader_challenge':
        from ..lead.challenge import study
        return study(db)
    if mode == 'leader_distance':
        from ..lead.distance import study
        return study(db)
    if mode == 'leader_earnings':
        from ..lead.earnings import study
        return study(db)
    if mode == 'leader_paired':
        from ..lead.paired import study
        return study(db)
    if mode == 'leader_overlay':
        from ..lead.overlay import study
        return study(db)
    if mode == 'leader_robust':
        from ..lead.robust import study
        return study(db)
    if mode == 'leader_explain':
        from ..lead.explain import study
        return study(db)
    if mode == 'leader_replica':
        from ..lead.replica import study
        return study(db)
    if mode == 'leader_trigger':
        from ..lead.trigger import study
        return study(db)
    if mode == 'leader_industry':
        from ..lead.industry import study
        return study(db)
    if mode == 'leader_learn':
        from ..lead.learn import study
        return study(db)
    if mode == 'leader_risk':
        from ..lead.risk import study
        return study(db)
    if mode == 'leader_forms':
        from ..lead.forms import study
        return study(db)
    if mode == 'choice':
        from ..pullback.inputs import study
        return study(db)
    if mode == 'retest':
        from ..pullback.bid import study
        return study(db)
    if mode == 'transfer':
        from ..pullback.validation import study
        return study(db)
    if mode == 'market_mlp':
        from ..pullback.payoff import study
        return study(db)
    if mode == 'duel':
        from ..pullback.orders import study
        return study(db)
    if mode == 'gate':
        from ..pullback.patience import study
        return study(db)
    if mode == 'pullback_checkpoint':
        from ..pullback.checkpoint import stage
        return stage(db)
    if mode == 'check':
        from ..pullback.atr import study
        return study(db)
    if mode == 'calibration':
        from ..pullback.evidence import study
        return study(db)
    if mode == 'stages':
        from ..pullback.diagnostic import study
        return study(db)
    if mode == 'flow':
        from ..pullback.shield import study
        return study(db)
    if mode in ('market_lstm','market_gru','market_cnn'):
        from ..pullback.report import study
        return study(db,{'market_lstm':'dip','market_gru':'fresh','market_cnn':'confirm'}[mode])
    if mode == 'chart':
        from ..pullback.pilot import study
        return study(db)
    if mode == 'mechanism':
        from ..joint.control import study
        return study(db)
    if mode == 'hybrid':
        from ..joint.decompose import study
        return study(db)
    if mode in ('volatility', 'downside'):
        from ..joint.reserve import study
        return study(db, fresh=mode=='downside')
    if mode in ('control', 'pairtime'):
        from ..joint.study import study
        return study(db, fresh=mode=='pairtime')
    if mode == 'relative':
        from .regimes import study
    elif mode == 'net':
        from .discovery import study
    elif mode == 'timing':
        from .market import study
    elif mode == 'screen':
        from .specialist import study
    elif mode == 'blend':
        from .transition import study
    elif mode == 'stable':
        from .robustness import study
    elif mode == 'capacity':
        from .resilience import study
    elif mode == 'paired':
        from .combined import study
    elif mode == 'audit':
        from .frozen import study
    elif mode == 'prospect':
        from .paper import study
    elif mode == 'vintage':
        from .forensics import study
    elif mode == 'overlap':
        from .diversify import study
    elif mode == 'episodes':
        from .opportunity import study
    else:
        raise ValueError('unknown extended horizon')
    study(db)
