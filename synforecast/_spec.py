"""Shared base of the frozen specs."""

from collections.abc import Mapping
from typing import Any, Self

from pydantic import BaseModel


class CheckedCopy(BaseModel):
    """A model whose ``model_copy`` builds a new model when it changes fields."""

    def model_copy(
        self, *, update: Mapping[str, Any] | None = None, deep: bool = False
    ) -> Self:
        """Copy the spec, validating ``update`` like constructor arguments.

        pydantic's ``model_copy`` skips validation and keeps every value the
        original derived from its fields, such as a cached property.

        Args:
            update: Field values to change in the copy.
            deep: Deep-copy the spec when ``update`` is empty.

        Raises:
            ValidationError: If ``update`` holds an invalid value or an
                unknown field.
        """
        if not update:
            return super().model_copy(deep=deep)
        fields = {name: getattr(self, name) for name in type(self).model_fields}
        return self.model_validate({**fields, **update})
