import hashlib
import json
from typing import Annotated

import numpy as np
from pydantic import BaseModel, BeforeValidator, ConfigDict, GetPydanticSchema, PlainSerializer
from pydantic_core import core_schema


Array = Annotated[
    np.ndarray,
    BeforeValidator(np.asarray, json_schema_input_type=list),
    PlainSerializer(lambda array: array.tolist(), return_type=list, when_used="json"),
]


def qcschema_field(model):
    """Use QCElemental's own QCSchema validation and wire representation."""
    def validate(value):
        return value if isinstance(value, model) else model.parse_obj(value)

    def serialize(value, info):
        return json.loads(value.json()) if info.mode == "json" else value.dict()

    return GetPydanticSchema(lambda _type, _handler: core_schema.no_info_plain_validator_function(
        validate,
        json_schema_input_schema=core_schema.dict_schema(),
        serialization=core_schema.plain_serializer_function_ser_schema(serialize, info_arg=True),
    ))


def _to_immutable(obj):
    if isinstance(obj, np.ndarray):
        obj = obj.tolist()
    if isinstance(obj, set):
        return frozenset(obj)
    elif isinstance(obj, list):
        return tuple(_to_immutable(x) for x in obj)
    elif isinstance(obj, dict):
        return tuple((k, _to_immutable(v)) for k, v in sorted(obj.items()))
    return obj


class Model(BaseModel):
    """Base class that all classes should subclass.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, validate_assignment=True)

    @property
    def _clsname(self):
        return type(self).__name__

    def get_hash(self):
        mash = hashlib.sha1()
        # QM result filenames depend on this JSON representation.
        mash.update(json.dumps(self.model_dump(mode="json")).encode("utf-8"))
        return mash.hexdigest()

    def __hash__(self):
        return hash(self.get_hash())

    def __eq__(self, other):
        try:
            other_hash = hash(other)
        except TypeError:
            other_hash = hash(_to_immutable(other))
        return hash(self) == other_hash
