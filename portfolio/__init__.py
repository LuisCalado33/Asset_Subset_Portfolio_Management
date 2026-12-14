"""
Permutation-equivariant portfolio allocation trained on random subsets of assets.

    config        fixed settings
    data          market panels, point-in-time universe, walk-forward splits
    features      per-asset features and their historical scale
    sampling      random groups for training and for the scale
    models        Deep Sets network and the flat MLP of the architecture ablation
    training      buy-and-hold mean-variance objective and training loop
    backtest      ensemble backtest with costs
    baselines     benchmark portfolios
    equivariance  equivariance error of a network during training (architecture ablation)
    analysis      loading results, metrics, choice of λ and epochs on the validation years
"""
