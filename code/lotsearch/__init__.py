"""Algorithm 1 of the paper, a heuristic for many lots that weighs risk. For expected value alone use
`taxcoord.integer`, which is faster and has a proven bound. Start with `optimizer.optimize`.

The modules are more general than the paper needs. The simulator, for example, also knows annuities and conversions.
"""
