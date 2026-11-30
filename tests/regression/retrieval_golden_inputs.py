"""Pure synthetic inputs and deterministic parameter fills for numeric contracts."""
import hashlib
import numpy as np
import torch


# CPU normal_ uses architecture-specific Box–Muller math. Check these two
# synthetic initializations numerically; every other parameter keeps its hash.
NORMAL_INITIALIZATION_KEYS = (
    "baseline.eeg_encoder.stage_identity",
    "baseline.eeg_encoder.pool_queries",
)


def collect(config_module, model_module, loss_function, grid_size, *, default_five=False):
    torch.set_num_threads(1)
    torch.manual_seed(999)
    kwargs = dict(channels=4, token_dim=8, target_dim=8, attention_heads=2,
                  correction_dim=16, correction_heads=4, correction_ff=32)
    if not default_five:
        kwargs['grid_size'] = grid_size
    config = config_module.ModelConfig(**kwargs)
    baseline = model_module.Baseline(config).double()
    head = model_module.CorrectionHead(config).double()
    # Preserve construction/RNG evidence before the deterministic forward fill.
    initial = {name: hashlib.sha256(value.detach().numpy().tobytes()).hexdigest()
               for prefix, model in (("baseline", baseline), ("head", head))
               for key, value in model.state_dict().items() for name in [prefix + "." + key]}
    normal_initial = {
        "initial." + name: baseline.state_dict()[name.removeprefix("baseline.")].numpy().copy()
        for name in NORMAL_INITIALIZATION_KEYS
    }
    rng_sha = hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()
    with torch.no_grad():
        for model in (baseline, head):
            for index, (name, value) in enumerate(model.named_parameters()):
                data = np.sin(np.arange(value.numel(), dtype=np.float64) * .071 + index * .19)
                value.copy_(torch.from_numpy(data.reshape(value.shape)) * .17)
        baseline.log_gamma.fill_(np.log(7.))
    baseline.configure_stage('B')
    head.eval()
    eeg = torch.from_numpy(np.sin(np.arange(4 * 4 * 250, dtype=np.float64).reshape(4, 4, 250) * .013))
    visual = torch.from_numpy(np.cos(np.arange(4 * grid_size * 8, dtype=np.float64).reshape(4, grid_size, 8) * .037))
    out = baseline(eeg, visual, materialize_cells=True)
    z = baseline.canonical_z(out['U'])
    delta = head(z, out['logP0'], out['gamma'], out['C'])
    logp = model_module.corrected_log_posterior(out['logP0'], delta, .1, 9)
    scores = model_module.factorized_scores(out['U'], out['W'], logp.exp(), out['gamma'])
    loss = loss_function(scores)
    loss.backward()
    values = {**normal_initial,
              **{key: value.detach().numpy() for key, value in out.items()},
              'z': z.detach().numpy(), 'delta': delta.detach().numpy(),
              'log_posterior': logp.detach().numpy(), 'scores': scores.detach().numpy(),
              'loss': loss.detach().numpy(), 'grad_evidence': baseline.evidence_vectors.grad.numpy(),
              'grad_readout': head.output.weight.grad.numpy()}
    return values, {'initial_state_sha256': initial, 'post_construction_rng_sha256': rng_sha}
