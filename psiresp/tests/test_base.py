import pytest
import numpy as np

from psiresp.base import _to_immutable


@pytest.mark.parametrize("object_in, object_out", [
    (np.ones(3), (1, 1, 1)),
    (np.zeros((2, 2)), ((0, 0), (0, 0))),  # recursive list
    ({1, 2, 3}, frozenset({1, 2, 3})),
    (
        [{'key': {'key3': 3, 'key2': {1, 2}}}],
        ((('key', (('key2', frozenset({1, 2})), ('key3', 3))),),)
    )
])
def test_to_immutable(object_in, object_out):
    immuted = _to_immutable(object_in)
    assert immuted == object_out
    hash(immuted)


def test_native_pydantic_job_roundtrip(dmso):
    from pydantic import BaseModel, ValidationError
    from psiresp import Job

    class Request(BaseModel):
        job: Job

    job = Job(molecules=[dmso])
    job.charge_constraints.add_charge_sum_constraint_for_molecule(dmso, indices=[1, 2])
    assert Job().charge_constraints.n_constraints == 0
    job.molecules[0].stage_1_restrained_charges = np.zeros(dmso.n_atoms)
    request = Request(job=job)
    restored = Request.model_validate_json(request.model_dump_json()).job
    np.testing.assert_array_equal(restored.molecules[0].coordinates, dmso.coordinates)
    assert restored.charge_constraints.n_constraints == 1
    assert isinstance(restored.molecules[0].stage_1_restrained_charges, np.ndarray)
    with pytest.raises(ValidationError):
        restored.molecules[0].charge = "invalid"
