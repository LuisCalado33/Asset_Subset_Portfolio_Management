"""
Fixed settings shared by training, evaluation and benchmarks.

The risk aversion λ and the number of training epochs are not here. Every block is
trained on a grid of both (run_experiments.py), and each model uses, in every test
block, the grid point with the best Sharpe ratio over the validation blocks among the λ
of VALIDATION_RISK_AVERSIONS (analysis.validation_choice).
"""

# ── Markets ───────────────────────────────────────────────────────────────────────────
# Order in which the markets of a data directory are loaded when several are used at
# once. It fixes the order of the multi-market sampler, and so its random draws: it is the
# order of the runs of the paper. Markets not listed here come after, alphabetically.
MARKET_ORDER = ("canada", "us", "europe", "japan")
REFERENCE_MARKET = "us"       # its first session anchors the calendar of every market

# ── Walk-forward ──────────────────────────────────────────────────────────────────────
FIRST_TEST_OFFSET = 5         # block b tests calendar year anchor.year + FIRST_TEST_OFFSET + b
N_BLOCKS = 20                 # years 2006-2025
VALIDATION_BLOCKS = tuple(range(0, 5))           # 2006-2010: choice of λ and epochs
TEST_BLOCKS = tuple(range(5, N_BLOCKS))          # 2011-2025: reported results
VALIDATION_RISK_AVERSIONS = (1.0, 10.0, 100.0)   # λ the validation chooses from: low, high and very high risk aversion

# ── Samples ───────────────────────────────────────────────────────────────────────────
WINDOW = 252          # sessions of history behind each decision (feature window)
HORIZON = 20          # holding period and rebalancing interval, in sessions
GROUP_SIZE = 20       # assets per group, in training and in the evaluation ensemble
N_FEATURES = 15

# ── Feature scale ─────────────────────────────────────────────────────────────────────
SCALE_GROUPS = 20_000         # training groups used to estimate the scale of each block
SCALE_SEED = 7919             # its generator, independent of the run seed

# ── Training ──────────────────────────────────────────────────────────────────────────
BATCH_SIZE = 64
SAMPLES_PER_EPOCH = 8_000     # 125 optimizer steps per epoch
LEARNING_RATE = 1e-4

# ── Architecture ──────────────────────────────────────────────────────────────────────
WIDTH = 64                    # channels of the hidden layers
HIDDEN_LAYERS = 1
AGGREGATORS = ("self", "max")  # Deep Sets aggregators (any of self, mean, max, std)

# ── Evaluation ────────────────────────────────────────────────────────────────────────
EVAL_SAMPLES = 100_000        # groups per rebalance in the ensemble
EVAL_BATCH_SIZE = 4_096
PORTFOLIO_SIZE = 20           # assets kept after pruning (and held by the top-20 benchmarks)
TRANSACTION_COST = 0.0005     # 5 bp per unit of turnover (purchases + sales)
PERIODS_PER_YEAR = 252
