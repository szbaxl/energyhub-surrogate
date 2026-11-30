# Relationship to multi-energy foundation-model research

The project targets the intersection of optimization, machine learning and coupled energy systems. Its scope is deliberately narrower than a complete doctoral research program.

The implemented extensions now include a variational Bayesian dispatch model and real adaptation of the thesis-mentioned IBM TinyTimeMixer model. See [BNN/TTM methods](bnn-ttm.md) for task separation and [measured results](../results/bnn-ttm.md). TTM forecasts operational inputs; it does not directly approximate network optimization.

| Thesis theme | Implemented evidence | Remaining research |
|---|---|---|
| Dataset construction | Seeded operational scenarios, optimizer labels, recorded schema and provenance | Licensed real infrastructure datasets, network diversity, failure taxonomy |
| Self-supervised learning | Masked temporal feature reconstruction | Cross-topology structural learning and heterogeneous graph encoding |
| Downstream optimization surrogate | Joint dispatch prediction for four energy carriers and a battery | AC optimal power flow, nonlinear gas/heat flow, security constraints |
| Physics-inspired ML | Balance regularization, capacity parameterization, exact LP repair | Differentiable network solvers and physical guarantees beyond the hub approximation |
| Trustworthy prediction | Ensemble spread, conformal calibration, stress test and separate raw/repaired checks | Strong OOD detection, explanations, robust chance constraints |
| Prescriptive analytics | Optimal dispatch labels and realized cost-gap reporting | Decision-focused training and uncertainty-aware flexibility booking |
| Operational validation | Offline CPU benchmark and checkpoint inference | Controller interface, real hardware timing and HIL experiments |
| Model generality | Reused backbone across varied operating parameters | Large pretraining corpus, topology transfer, mixture of experts, federated learning |

## Practical next experiments

1. Repeat the pretrained-single-model versus scratch comparison over at least five seeds and 8/24/48/96 labeled episodes. Add an equal-total-compute scratch run.
2. Add parameter-held-out conversion efficiencies and device outage families; capacities alone do not establish structural transfer.
3. Introduce a graph simulator adapter, validate conservation and network state against a trusted solver, then add typed carrier and converter edges.
4. Add a decision-cost objective and compare optimization warm starts with post-processing repair. Measure full inference-plus-correction latency against direct optimization.
5. Test uncertainty under distribution shift with interval width, coverage and decision regret, then assess a controller replay before any HIL claim.

## Primary references

- [GridFM community overview](https://gridfm.org/about/): foundation-model tools and research for electricity systems.
- [GridFM GraphKit](https://github.com/gridfm/gridfm-graphkit): a related graph-based power-system learning codebase; no code is vendored here.
- [pandapipes coupled energy networks](https://pandapipes.readthedocs.io/en/latest/multi_energy_nets.html): gas/electricity coupling through conversion units.
- [SciPy `linprog`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linprog.html): linear optimization backend.
- [PyTorch TransformerEncoder](https://docs.pytorch.org/docs/stable/generated/torch.nn.TransformerEncoder.html): encoder implementation.

This is an independent project. References indicate technical context and possible integration paths, not affiliation, shared datasets or validated equivalence.
