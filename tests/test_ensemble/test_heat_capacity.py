"""Heat-capacity targets for differentiable trajectory reweighting."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from chemtrain.learn import difftre
from chemtrain.quantity import observables, targets


def test_heat_capacity_targets_and_loss_gradient():
    """Only the isobaric target includes the pressure-volume fluctuations."""
    position = jnp.zeros((2, 3))
    builder = targets.TargetBuilder()
    builder['cv'] = targets.init_heat_capacity_nvt(target=3.25)
    builder['cp'] = targets.init_heat_capacity_npt(target=5.)
    spec, compute = builder.build(dict(kT=2., pressure=2., r_init=position))
    obs, losses, values = targets.split_target_dict(spec)
    loss = difftre.init_default_loss_fn(obs, losses)

    def volume(length):
        state = SimpleNamespace(position=position, box=jnp.array([1., 1., length]))
        return compute['volume'](state)

    volumes = jax.vmap(volume)(jnp.array([1., 3.]))

    def objective(scale):
        quantities = dict(energy=scale * jnp.array([-1., 1.]), volume=volumes)
        return loss(quantities, jnp.array([0.5, 0.5]), {}, values)

    # Cv = 3 + scale**2 / 4 and Cp = 3 + (scale + 2)**2 / 4.
    (value, prediction), grad = jax.value_and_grad(objective, has_aux=True)(1.)
    np.testing.assert_allclose(prediction['cv'], 3.25)
    np.testing.assert_allclose(prediction['cp'], 5.25)
    np.testing.assert_allclose(value, 0.0625)
    np.testing.assert_allclose(grad, 0.75)


@pytest.mark.parametrize('volume_first', [False, True])
def test_isobaric_target_shares_volume(volume_first):
    builder = targets.TargetBuilder()
    if volume_first:
        builder['volume'] = targets.init_volume_target(target=2.)
    builder['cp'] = targets.init_heat_capacity_npt()
    if not volume_first:
        builder['volume'] = targets.init_volume_target(target=2.)
    spec, compute = builder.build(dict(kT=2., pressure=2., dof=6))
    assert set(compute) == {'volume'}
    assert set(spec) == {'volume', 'cp'}
    quantities = dict(energy=jnp.array([-1., 1.]), volume=jnp.array([1., 3.]))
    weights = np.array([0.25, 0.75])
    predictions = {
        key: target['traj_fn'](quantities, weights=weights, pressure=3.)
        for key, target in spec.items()
    }
    np.testing.assert_allclose(predictions['cp'], 6.)
    np.testing.assert_allclose(predictions['volume'], 2.5)
    np.testing.assert_array_equal(weights, [0.25, 0.75])


def test_heat_capacity_with_statepoint_volume():
    # A reference volume must not replace the volume of each NPT snapshot.
    state = dict(kT=2., dof=6, pressure=2., volume=2.)
    quantities = dict(energy=jnp.array([-1., 1.]), volume=jnp.array([1., 3.]))
    cv = observables.init_heat_capacity_nvt(**state)
    cp = observables.init_heat_capacity_npt(**state)
    np.testing.assert_allclose(cv(quantities), 3.25)
    np.testing.assert_allclose(cp(quantities), 5.25)


def test_unweighted_heat_capacity_per_replica():
    quantities = dict(energy=jnp.array([[0., 2.], [0., 4.], [0., 3.]]),
                      volume=jnp.array([[1., 3.], [3., 2.], [2., 2.5]]))
    cv = observables.init_heat_capacity_nvt(kT=2., dof=6)
    cp = observables.init_heat_capacity_npt(kT=2., dof=6, pressure=2.)
    np.testing.assert_allclose(cv(quantities), [3., 3. + 1. / 6.])
    np.testing.assert_allclose(cp(quantities), [3. + 2. / 3., 3.])


def test_discarded_frame_does_not_change_heat_capacity():
    """A high-energy first frame can have negligible weight after reweighting."""
    cp = observables.init_heat_capacity_npt(kT=2., dof=6, pressure=2.)
    u = jnp.array([1.e9, -1., 1.], dtype=jnp.float32)
    v = jnp.array([5., 1., 3.], dtype=jnp.float32)
    weights = jnp.array([0., 0.5, 0.5], dtype=jnp.float32)

    def capacity(scale):
        return cp(dict(energy=scale * u, volume=v), weights=weights)

    np.testing.assert_allclose(jax.value_and_grad(capacity)(1.), [5.25, 1.5])


@pytest.mark.parametrize('npt', [False, True])
@pytest.mark.parametrize('linearized', [False, True])
def test_heat_capacity_independent_of_energy_zero(npt, linearized):
    if npt:
        fn = observables.init_heat_capacity_npt(
            kT=2., dof=6, pressure=1.5, linearized=linearized)
    else:
        fn = observables.init_heat_capacity_nvt(
            kT=2., dof=6, linearized=linearized)

    def heat_capacity(scale, offset):
        u = jnp.array([-4., -2., 1., 3.], dtype=jnp.float32)
        v = jnp.array([2., 3., 5., 4.], dtype=jnp.float32)
        weights = jax.nn.softmax(-scale * u)
        return fn(dict(energy=u + offset, volume=v), weights=weights)

    value_and_grad = jax.jit(jax.value_and_grad(heat_capacity))
    np.testing.assert_allclose(value_and_grad(0.1, -65536.),
                               value_and_grad(0.1, 0.), rtol=1.e-5)
