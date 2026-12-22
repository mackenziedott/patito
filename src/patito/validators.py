"""Module for validating datastructures with respect to model specifications."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Sequence
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    cast,
    overload,
)

import polars as pl
from pydantic.aliases import AliasGenerator
from typing_extensions import get_args

from patito._pydantic.dtypes import is_optional
from patito._pydantic.dtypes.utils import unwrap_optional
from patito.exceptions import (
    ColumnDTypeError,
    DataFrameValidationError,
    ErrorWrapper,
    MissingColumnsError,
    MissingValuesError,
    RowValueError,
    SuperfluousColumnsError,
)

try:
    import pandas as pd  # type: ignore

    _PANDAS_AVAILABLE = True
except ImportError:
    _PANDAS_AVAILABLE = False

if TYPE_CHECKING:
    from polars._typing import EngineType

    from patito import Model

ValidationMode = Literal["full", "schema_only", "deferred"]
_ErrorEntry = Callable[[Sequence[pl.DataFrame]], list[ErrorWrapper]]

VALID_POLARS_TYPES = {
    "enum": {pl.Categorical},
    "boolean": {pl.Boolean},
    "string": {pl.String, pl.Datetime, pl.Date},
    "number": {pl.Float32, pl.Float64},
    "integer": {
        pl.Int8,
        pl.Int16,
        pl.Int32,
        pl.Int64,
        pl.UInt8,
        pl.UInt16,
        pl.UInt32,
        pl.UInt64,
    },
}

_LF_EXPLODE_KWARGS: dict[str, Any] = (
    {"empty_as_null": False}
    if "empty_as_null" in inspect.signature(pl.LazyFrame.explode).parameters
    else {}
)
_EXPR_EXPLODE_KWARGS: dict[str, Any] = (
    {"empty_as_null": False}
    if "empty_as_null" in inspect.signature(pl.Expr.explode).parameters
    else {}
)


def _static_error(error: ErrorWrapper) -> _ErrorEntry:
    """Wrap an already-resolved validation error as a plan entry."""

    def _resolve(_results: Sequence[pl.DataFrame]) -> list[ErrorWrapper]:
        return [error]

    return _resolve


@overload
def _transform_df(
    dataframe: pl.LazyFrame,
    schema: type[Model],
    frame_schema: pl.Schema | None = None,
) -> pl.LazyFrame: ...


@overload
def _transform_df(
    dataframe: pl.DataFrame,
    schema: type[Model],
    frame_schema: pl.Schema | None = None,
) -> pl.DataFrame: ...


def _transform_df(
    dataframe: pl.DataFrame | pl.LazyFrame,
    schema: type[Model],
    frame_schema: pl.Schema | None = None,
) -> pl.DataFrame | pl.LazyFrame:
    """Transform any properties of the dataframe according to the model.

    Currently only supports using AliasGenerator to transform column names to match a model.

    Args:
        dataframe: Polars DataFrame or LazyFrame to be validated.
        schema: Patito model which specifies how the dataframe should be structured.
        frame_schema: Optional pre-collected schema to avoid extra ``collect_schema()`` calls.

    """
    if alias_gen := schema.model_config.get("alias_generator"):
        if isinstance(alias_gen, AliasGenerator):
            alias_func = alias_gen.validation_alias or alias_gen.alias
            if alias_func is None:
                return dataframe
        else:  # alias_gen is a function
            alias_func = alias_gen

        if frame_schema is not None:
            orig_cols = frame_schema.names()
        elif isinstance(dataframe, pl.LazyFrame):
            orig_cols = dataframe.collect_schema().names()
        else:
            orig_cols = list(dataframe.columns)
        new_cols: list[str] = [alias_func(field_name) for field_name in orig_cols]  # type: ignore
        if orig_cols != new_cols:
            dataframe = dataframe.rename(dict(zip(orig_cols, new_cols)))
    return dataframe


def _resolve_ref(ref_key: str, schema: type[Model]) -> dict[str, Any] | None:
    """Resolve a JSON schema ``$ref`` key against a model's ``$defs``."""
    short_key = ref_key.split("/")[-1]
    model_defs = schema.model_schema.get("$defs", {})
    if ref_key in model_defs:
        return cast(dict[str, Any], model_defs[ref_key])
    if short_key in model_defs:
        return cast(dict[str, Any], model_defs[short_key])
    json_defs = schema.model_json_schema().get("$defs", {})
    return cast(
        "dict[str, Any] | None",
        json_defs.get(ref_key) or json_defs.get(short_key),
    )


def _extract_enum_values(
    props: dict[str, Any], schema: type[Model]
) -> list[Any] | None:
    """Extract permitted enum values from a field's JSON schema properties."""
    if "enum" in props:
        return cast(list[Any], props["enum"])
    if "$ref" in props:
        ref_props = _resolve_ref(props["$ref"], schema)
        if ref_props is not None:
            return _extract_enum_values(ref_props, schema)
        return None
    if "items" in props:
        return _extract_enum_values(props["items"], schema)
    for item in props.get("anyOf", []):
        found = _extract_enum_values(item, schema)
        if found is not None:
            return found
    return None


def _build_enum_expr(
    column_name: str,
    polars_type: pl.DataType,
    enum_values: list[Any],
    schema: type[Model],
) -> pl.Expr:
    """Build a lazy aggregation expression yielding unique impermissible values."""
    allowed_non_null = [v for v in enum_values if v is not None]
    if isinstance(polars_type, pl.List):
        cur_dtype: pl.DataType = polars_type
        cur_ann: Any = schema.model_fields[column_name].annotation
        value_expr = pl.col(column_name)
        while isinstance(cur_dtype, pl.List):
            cur_ann = unwrap_optional(cur_ann)
            list_args = get_args(cur_ann)
            cur_ann = list_args[0] if list_args else Any
            value_expr = value_expr.filter(value_expr.list.len() > 0).explode(
                **_EXPR_EXPLODE_KWARGS
            )
            assert cur_dtype.inner is not None
            cur_dtype = cast(pl.DataType, cur_dtype.inner)
        allow_null = is_optional(cur_ann)
        cmp_expr = (
            value_expr.cast(pl.String)
            if isinstance(cur_dtype, (pl.Enum, pl.Categorical))
            else value_expr
        )
    else:
        allow_null = column_name in schema.nullable_columns
        value_expr = pl.col(column_name)
        cmp_expr = (
            value_expr.cast(pl.String)
            if isinstance(polars_type, (pl.Enum, pl.Categorical))
            else value_expr
        )

    if allow_null:
        bad_mask = ~cmp_expr.is_in(allowed_non_null) & value_expr.is_not_null()
    else:
        bad_mask = ~cmp_expr.is_in(allowed_non_null) | value_expr.is_null()
    return value_expr.filter(bad_mask).unique().implode()


def _build_bound_checks(
    column_name: str, column_properties: dict[str, Any]
) -> list[pl.Expr]:
    """Build boolean bound-check expressions from JSON schema properties."""
    col = pl.col(column_name)
    filters: dict[str, Callable[[Any], pl.Expr]] = {
        "maximum": lambda v, col=col: col <= v,
        "exclusiveMaximum": lambda v, col=col: col < v,
        "minimum": lambda v, col=col: col >= v,
        "exclusiveMinimum": lambda v, col=col: col > v,
        "multipleOf": lambda v, col=col: (col == 0) | ((col % v) == 0),
        "const": lambda v, col=col: col == v,
        "pattern": lambda v, col=col: col.str.contains(v),
        "minLength": lambda v, col=col: col.str.len_chars() >= v,
        "maxLength": lambda v, col=col: col.str.len_chars() <= v,
    }
    if "anyOf" in column_properties:
        checks = [
            check(x[key])
            for key, check in filters.items()
            for x in column_properties["anyOf"]
            if key in x
        ]
    else:
        checks = []
    checks += [
        check(column_properties[key])
        for key, check in filters.items()
        if key in column_properties
    ]
    return checks


def _build_validation_entries(  # noqa: C901
    frame_schema: pl.Schema,
    schema: type[Model],
    lf: pl.LazyFrame | None,
    plans: list[pl.LazyFrame],
    columns: Sequence[str] | None = None,
    allow_missing_columns: bool = False,
    allow_superfluous_columns: bool = False,
    loc_prefix: str = "",
) -> list[_ErrorEntry]:
    """Collect schema errors immediately and optionally register lazy data check plans."""
    entries: list[_ErrorEntry] = []
    frame_names = frame_schema.names()
    schema_subset = schema.columns if columns is None else columns
    column_subset = frame_names if columns is None else columns
    frame_name_set = set(frame_names)
    column_subset_set = set(column_subset)
    schema_column_set = set(schema.columns)

    if not allow_missing_columns:
        for missing_column in schema_subset:
            if missing_column in frame_name_set:
                continue
            col_info = schema.column_infos.get(missing_column)
            if col_info is not None and col_info.allow_missing:
                continue
            entries.append(
                _static_error(
                    ErrorWrapper(
                        MissingColumnsError("Missing column"),
                        loc=f"{loc_prefix}{missing_column}",
                    )
                )
            )

    if not (allow_superfluous_columns or schema.model_config.get("extra") == "allow"):
        for superfluous_column in column_subset:
            if superfluous_column in schema_column_set:
                continue
            entries.append(
                _static_error(
                    ErrorWrapper(
                        SuperfluousColumnsError("Superfluous column"),
                        loc=f"{loc_prefix}{superfluous_column}",
                    )
                )
            )

    # Phase 1: determine dtype errors and invalid columns up front so Phase 2
    # never executes incompatible expressions or unnests non-struct columns.
    valid_dtypes = schema.valid_dtypes
    model_dtypes = schema.dtypes
    schema_properties = schema._schema_properties()
    invalid_dtype_columns: set[str] = set()
    dtype_errors: dict[str, ErrorWrapper] = {}

    for column_name in schema_properties:
        if column_name not in frame_name_set or column_name not in column_subset_set:
            continue
        polars_type = frame_schema[column_name]
        expected_dtype = model_dtypes[column_name]
        if expected_dtype == pl.Struct:
            if not isinstance(polars_type, pl.Struct):
                invalid_dtype_columns.add(column_name)
                dtype_errors[column_name] = ErrorWrapper(
                    ColumnDTypeError(
                        f"Polars dtype {polars_type} does not match model field type."
                    ),
                    loc=f"{loc_prefix}{column_name}",
                )
        elif expected_dtype == pl.List(pl.Struct):
            if not (
                isinstance(polars_type, pl.List)
                and isinstance(polars_type.inner, pl.Struct)
            ):
                invalid_dtype_columns.add(column_name)
                dtype_errors[column_name] = ErrorWrapper(
                    ColumnDTypeError(
                        f"Polars dtype {polars_type} does not match model field type."
                    ),
                    loc=f"{loc_prefix}{column_name}",
                )
        elif polars_type not in valid_dtypes[column_name]:
            invalid_dtype_columns.add(column_name)
            dtype_errors[column_name] = ErrorWrapper(
                ColumnDTypeError(
                    f"Polars dtype {polars_type} does not match model field type."
                ),
                loc=f"{loc_prefix}{column_name}",
            )

    scalar_exprs: list[pl.Expr] = []
    scalar_plan_idx: int | None = None

    def _add_scalar(expr: pl.Expr) -> str:
        alias = f"__pt_{len(scalar_exprs)}"
        scalar_exprs.append(expr.alias(alias))
        return alias

    def _scalar_value(results: Sequence[pl.DataFrame], alias: str) -> Any:
        assert scalar_plan_idx is not None
        return results[scalar_plan_idx].item(0, alias)

    # Check non-nullable columns for nulls in deterministic model order (Phase 2 only)
    if lf is not None:
        non_nullable = schema.non_nullable_columns
        for column in schema.columns:
            if (
                column not in non_nullable
                or column not in column_subset_set
                or column not in frame_name_set
            ):
                continue
            null_alias = _add_scalar(pl.col(column).null_count())
            loc = f"{loc_prefix}{column}"

            def _decode_nulls(
                results: Sequence[pl.DataFrame],
                alias: str = null_alias,
                err_loc: str = loc,
            ) -> list[ErrorWrapper]:
                num_missing = int(_scalar_value(results, alias) or 0)
                if num_missing:
                    return [
                        ErrorWrapper(
                            MissingValuesError(
                                f"{num_missing} missing "
                                f"{'value' if num_missing == 1 else 'values'}"
                            ),
                            loc=err_loc,
                        )
                    ]
                return []

            entries.append(_decode_nulls)

        # Check non-nullable list items for nulls (Phase 2 only)
        for column, dtype in model_dtypes.items():
            if (
                column not in column_subset_set
                or column not in frame_name_set
                or column in invalid_dtype_columns
                or not isinstance(dtype, pl.List)
            ):
                continue

            annotation = schema.model_fields[column].annotation
            list_type = unwrap_optional(annotation)
            list_args = get_args(list_type)
            if list_args and is_optional(list_args[0]):
                continue

            list_null_alias = _add_scalar(
                pl.col(column)
                .drop_nulls()
                .list.eval(pl.element().is_null())
                .list.sum()
                .sum()
            )
            loc = f"{loc_prefix}{column}"

            def _decode_list_nulls(
                results: Sequence[pl.DataFrame],
                alias: str = list_null_alias,
                err_loc: str = loc,
            ) -> list[ErrorWrapper]:
                num_missing = int(_scalar_value(results, alias) or 0)
                if num_missing:
                    return [
                        ErrorWrapper(
                            MissingValuesError(
                                f"{num_missing} missing "
                                f"{'value' if num_missing == 1 else 'values'} in lists"
                            ),
                            loc=err_loc,
                        )
                    ]
                return []

            entries.append(_decode_list_nulls)

    # Per-column checks in exact model schema property order
    for column_name, column_properties in schema_properties.items():
        if column_name not in frame_name_set or column_name not in column_subset_set:
            continue

        loc = f"{loc_prefix}{column_name}"
        polars_type = frame_schema[column_name]
        expected_dtype = model_dtypes[column_name]
        column_info = schema.column_infos[column_name]

        if column_name in dtype_errors:
            entries.append(_static_error(dtype_errors[column_name]))

        # Enum / Literal check (Phase 2 only; skipped when column dtype is invalid)
        if lf is not None and column_name not in invalid_dtype_columns:
            enum_values = _extract_enum_values(column_properties, schema)
            if enum_values is not None:
                enum_alias = _add_scalar(
                    _build_enum_expr(column_name, polars_type, enum_values, schema)
                )

                def _decode_enum(
                    results: Sequence[pl.DataFrame],
                    alias: str = enum_alias,
                    err_loc: str = loc,
                ) -> list[ErrorWrapper]:
                    raw = _scalar_value(results, alias)
                    values = raw.to_list() if isinstance(raw, pl.Series) else list(raw)
                    impermissible = set(values)
                    if impermissible:
                        return [
                            ErrorWrapper(
                                RowValueError(
                                    f"Rows with invalid values: {impermissible}."
                                ),
                                loc=err_loc,
                            )
                        ]
                    return []

                entries.append(_decode_enum)

        # Uniqueness check (Phase 2 only; skipped when column dtype is invalid)
        if (
            lf is not None
            and column_info.unique
            and column_name not in invalid_dtype_columns
        ):
            dup_alias = _add_scalar(
                pl.col(column_name).is_duplicated().sum().fill_null(0)
            )

            def _decode_unique(
                results: Sequence[pl.DataFrame],
                alias: str = dup_alias,
                err_loc: str = loc,
            ) -> list[ErrorWrapper]:
                num_duplicated = int(_scalar_value(results, alias) or 0)
                if num_duplicated > 0:
                    return [
                        ErrorWrapper(
                            RowValueError(
                                f"{num_duplicated} rows with duplicated values."
                            ),
                            loc=err_loc,
                        )
                    ]
                return []

            entries.append(_decode_unique)

        is_struct_col = False

        # Intercept struct columns and recurse
        if expected_dtype == pl.Struct:
            is_struct_col = True
            if column_name not in invalid_dtype_columns:
                assert isinstance(polars_type, pl.Struct)
                nested_annotation = schema.model_fields[column_name].annotation
                assert nested_annotation is not None
                nested_schema = (
                    unwrap_optional(nested_annotation)
                    if is_optional(nested_annotation)
                    else nested_annotation
                )
                inner_schema = pl.Schema({f.name: f.dtype for f in polars_type.fields})
                sub_lf: pl.LazyFrame | None = None
                if lf is not None:
                    # Always exclude null outer structs before unnesting so inner
                    # fields don't emit duplicate MissingValuesErrors.
                    sub_lf = (
                        lf.filter(pl.col(column_name).is_not_null())
                        .select(column_name)
                        .unnest(column_name)
                    )
                entries.extend(
                    _build_validation_entries(
                        frame_schema=inner_schema,
                        schema=nested_schema,
                        lf=sub_lf,
                        plans=plans,
                        loc_prefix=f"{loc}.",
                    )
                )

        # Intercept list-of-struct columns and recurse
        elif expected_dtype == pl.List(pl.Struct):
            is_struct_col = True
            if column_name not in invalid_dtype_columns:
                assert isinstance(polars_type, pl.List) and isinstance(
                    polars_type.inner, pl.Struct
                )
                list_annotation = schema.model_fields[column_name].annotation
                assert list_annotation is not None
                if is_optional(list_annotation):
                    list_annotation = unwrap_optional(list_annotation)
                nested_annotation = get_args(list_annotation)[0]
                nested_schema = (
                    unwrap_optional(nested_annotation)
                    if is_optional(nested_annotation)
                    else nested_annotation
                )
                inner_schema = pl.Schema(
                    {f.name: f.dtype for f in polars_type.inner.fields}
                )
                sub_lf = None
                if lf is not None:
                    # Always drop null outer lists and null list items before
                    # unnesting so inner fields don't emit duplicate errors.
                    sub_lf = (
                        lf.select(column_name)
                        .filter(pl.col(column_name).list.len() > 0)
                        .explode(column_name, **_LF_EXPLODE_KWARGS)
                        .filter(pl.col(column_name).is_not_null())
                        .unnest(column_name)
                    )
                entries.extend(
                    _build_validation_entries(
                        frame_schema=inner_schema,
                        schema=nested_schema,
                        lf=sub_lf,
                        plans=plans,
                        loc_prefix=f"{loc}.",
                    )
                )

        if lf is None or column_name in invalid_dtype_columns:
            continue

        # Bound checks (Phase 2; scalar/non-struct columns only)
        if not is_struct_col:
            checks = _build_bound_checks(column_name, column_properties)
            if checks:
                bound_expr = (
                    (~checks[0]).sum()
                    if len(checks) == 1
                    else pl.any_horizontal([~check for check in checks]).sum()
                )
                bound_alias = _add_scalar(bound_expr)

                def _decode_bounds(
                    results: Sequence[pl.DataFrame],
                    alias: str = bound_alias,
                    err_loc: str = loc,
                ) -> list[ErrorWrapper]:
                    n_invalid_rows = int(_scalar_value(results, alias) or 0)
                    if n_invalid_rows > 0:
                        return [
                            ErrorWrapper(
                                RowValueError(
                                    f"{n_invalid_rows} row{'' if n_invalid_rows == 1 else 's'} "
                                    "with out of bound values."
                                ),
                                loc=err_loc,
                            )
                        ]
                    return []

                entries.append(_decode_bounds)

        # Custom Field(constraints=...) subplan (Phase 2; supported on struct columns too)
        if column_info.constraints is not None:
            custom_constraints = column_info.constraints
            if isinstance(custom_constraints, pl.Expr):
                custom_constraints = [custom_constraints]
            if not custom_constraints:
                continue
            constraints = pl.any_horizontal(
                [constraint.not_() for constraint in custom_constraints]
            )
            root_names = constraints.meta.root_names()
            can_evaluate = True
            for root_name in root_names:
                if root_name == "*":
                    continue
                actual_name = column_name if root_name == "_" else root_name
                if (
                    actual_name not in frame_name_set
                    or actual_name in invalid_dtype_columns
                ):
                    can_evaluate = False
                    break
            if can_evaluate:
                constraint_lf = (
                    lf.with_columns(pl.col(column_name).alias("_"))
                    if "_" in root_names
                    else lf
                )
                constraint_plan_idx = len(plans)
                plans.append(
                    constraint_lf.filter(constraints).select(pl.len().alias("n"))
                )

                def _decode_constraint(
                    results: Sequence[pl.DataFrame],
                    plan_idx: int = constraint_plan_idx,
                    err_loc: str = loc,
                ) -> list[ErrorWrapper]:
                    n_illegal = int(results[plan_idx].item())
                    if n_illegal > 0:
                        return [
                            ErrorWrapper(
                                RowValueError(
                                    f"{n_illegal} row{'' if n_illegal == 1 else 's'} "
                                    "does not match custom constraints."
                                ),
                                loc=err_loc,
                            )
                        ]
                    return []

                entries.append(_decode_constraint)

    if lf is not None and scalar_exprs:
        scalar_plan_idx = len(plans)
        plans.append(lf.select(scalar_exprs))

    return entries


def _find_errors(
    dataframe: pl.DataFrame | pl.LazyFrame,
    schema: type[Model],
    columns: Sequence[str] | None = None,
    allow_missing_columns: bool = False,
    allow_superfluous_columns: bool = False,
    mode: Literal["full", "schema_only"] = "full",
    engine: EngineType = "auto",
    frame_schema: pl.Schema | None = None,
) -> list[ErrorWrapper]:
    """Validate the given dataframe or lazyframe.

    Args:
        dataframe: Polars DataFrame or LazyFrame to be validated.
        schema: Patito model which specifies how the dataframe should be structured.
        columns: If specified, only validate the given columns. Missing columns will
            check if any specified columns are missing from the inputted dataframe,
            and superfluous columns will check if any columns not specified in the
            schema are present in the columns list.
        allow_missing_columns: If True, missing columns will not be considered an error.
        allow_superfluous_columns: If True, additional columns will not be considered an error.
        mode: Validation mode, either ``"full"`` or ``"schema_only"``.
        engine: Execution engine forwarded to ``polars.collect_all``.
        frame_schema: Optional pre-collected schema to avoid extra ``collect_schema()`` calls.

    Returns:
        A list of patito.exception.ErrorWrapper instances. The specific validation
        error can be retrieved from the "exc" attribute on each error wrapper instance.

    """
    is_lazy = isinstance(dataframe, pl.LazyFrame)
    if frame_schema is None:
        frame_schema = dataframe.collect_schema() if is_lazy else dataframe.schema
    lf: pl.LazyFrame | None = None
    if mode == "full":
        lf = dataframe if is_lazy else dataframe.lazy()

    plans: list[pl.LazyFrame] = []
    entries = _build_validation_entries(
        frame_schema=frame_schema,
        schema=schema,
        lf=lf,
        plans=plans,
        columns=columns,
        allow_missing_columns=allow_missing_columns,
        allow_superfluous_columns=allow_superfluous_columns,
    )
    results = pl.collect_all(plans, engine=engine) if plans else []
    errors: list[ErrorWrapper] = []
    for entry in entries:
        errors.extend(entry(results))
    return errors


@overload
def validate(
    dataframe: pl.LazyFrame,
    schema: type[Model],
    columns: Sequence[str] | None = None,
    allow_missing_columns: bool = False,
    allow_superfluous_columns: bool = False,
    drop_superfluous_columns: bool = False,
    mode: ValidationMode = "full",
    engine: EngineType = "auto",
) -> pl.LazyFrame: ...


@overload
def validate(
    dataframe: pd.DataFrame | pl.DataFrame,
    schema: type[Model],
    columns: Sequence[str] | None = None,
    allow_missing_columns: bool = False,
    allow_superfluous_columns: bool = False,
    drop_superfluous_columns: bool = False,
    mode: Literal["full", "schema_only"] = "full",
    engine: EngineType = "auto",
) -> pl.DataFrame: ...


def validate(
    dataframe: pd.DataFrame | pl.DataFrame | pl.LazyFrame,
    schema: type[Model],
    columns: Sequence[str] | None = None,
    allow_missing_columns: bool = False,
    allow_superfluous_columns: bool = False,
    drop_superfluous_columns: bool = False,
    mode: ValidationMode = "full",
    engine: EngineType = "auto",
) -> pl.DataFrame | pl.LazyFrame:
    """Validate the given dataframe or lazyframe.

    Args:
        dataframe: Polars DataFrame, Polars LazyFrame, or pandas DataFrame to be
            validated.
        schema: Patito model which specifies how the dataframe should be structured.
        columns: Optional list of columns to validate. If not provided, all columns
            of the dataframe will be validated.
        allow_missing_columns: If True, missing columns will not be considered an error.
        allow_superfluous_columns: If True, additional columns will not be considered an error.
        drop_superfluous_columns: If True, drop any columns not specified in the schema before validation.
        mode: Validation mode. ``"full"`` (default) executes schema checks and a batched
            single-pass lazy aggregation over data checks without materializing the full
            frame. ``"schema_only"`` validates column names and dtypes without scanning
            rows. ``"deferred"`` (LazyFrame only) validates schema immediately and
            attaches data validation to execute during ``.collect()`` or ``.sink_*()``.
        engine: Execution engine forwarded to ``polars.collect_all`` (e.g. ``"auto"``,
            ``"in-memory"``, or ``"streaming"``).

    Returns:
        The validated Polars DataFrame or LazyFrame (preserving the input frame type).

    Raises:
        TypeError: If ``dataframe`` is not a Polars DataFrame/LazyFrame or pandas DataFrame.
        ValueError: If incompatible options or an invalid validation mode are passed.
        DataFrameValidationError: If the given dataframe does not match the given schema.

    """
    if drop_superfluous_columns and columns is not None:
        raise ValueError(
            "Cannot specify both 'columns' and 'drop_superfluous_columns'."
        )
    if mode not in ("full", "schema_only", "deferred"):
        raise ValueError(
            f"Invalid validation mode: {mode!r}. "
            "Expected 'full', 'schema_only', or 'deferred'."
        )

    is_lazy = isinstance(dataframe, pl.LazyFrame)
    if is_lazy:
        initial_schema = dataframe.collect_schema()
        polars_frame: pl.DataFrame | pl.LazyFrame = _transform_df(
            dataframe.clone(), schema, frame_schema=initial_schema
        )
    elif _PANDAS_AVAILABLE and isinstance(dataframe, pd.DataFrame):
        if mode == "deferred":
            raise ValueError("mode='deferred' is only supported for LazyFrame inputs.")
        polars_frame = _transform_df(pl.from_pandas(dataframe), schema)
    elif isinstance(dataframe, pl.DataFrame):
        if mode == "deferred":
            raise ValueError("mode='deferred' is only supported for LazyFrame inputs.")
        polars_frame = _transform_df(dataframe.clone(), schema)
    else:
        raise TypeError(
            "Expected a polars DataFrame, polars LazyFrame, or pandas DataFrame, "
            f"got {type(dataframe)}."
        )

    current_schema: pl.Schema
    if is_lazy:
        # Derive post-transform schema without triggering a second collect_schema().
        if alias_gen := schema.model_config.get("alias_generator"):
            if isinstance(alias_gen, AliasGenerator):
                alias_func = alias_gen.validation_alias or alias_gen.alias
            else:
                alias_func = alias_gen
            if alias_func is not None:
                current_schema = pl.Schema(
                    {alias_func(name): dtype for name, dtype in initial_schema.items()}  # type: ignore[misc]
                )
            else:
                current_schema = initial_schema
        else:
            current_schema = initial_schema
    else:
        current_schema = cast(pl.DataFrame, polars_frame).schema

    if drop_superfluous_columns:
        # NOTE: dropping rather than selecting to get the correct error messages
        schema_cols = set(schema.columns)
        to_drop = [col for col in current_schema.names() if col not in schema_cols]
        if to_drop:
            polars_frame = polars_frame.drop(to_drop)
            current_schema = pl.Schema(
                {
                    name: dtype
                    for name, dtype in current_schema.items()
                    if name in schema_cols
                }
            )

    if mode == "deferred":
        assert isinstance(polars_frame, pl.LazyFrame)
        frozen_columns = tuple(columns) if columns is not None else None
        schema_errors = _find_errors(
            dataframe=polars_frame,
            schema=schema,
            columns=frozen_columns,
            allow_missing_columns=allow_missing_columns,
            allow_superfluous_columns=allow_superfluous_columns,
            mode="schema_only",
            engine=engine,
            frame_schema=current_schema,
        )
        if schema_errors:
            raise DataFrameValidationError(errors=schema_errors, model=schema)

        validated_schema = current_schema

        def _validate_batch(df: pl.DataFrame) -> pl.DataFrame:
            batch_errors = _find_errors(
                dataframe=df,
                schema=schema,
                columns=frozen_columns,
                allow_missing_columns=allow_missing_columns,
                allow_superfluous_columns=allow_superfluous_columns,
                mode="full",
                engine="auto",
                frame_schema=df.schema,
            )
            if batch_errors:
                raise DataFrameValidationError(errors=batch_errors, model=schema)
            return df

        return polars_frame.map_batches(
            _validate_batch,
            schema=validated_schema,
            predicate_pushdown=False,
            projection_pushdown=False,
            slice_pushdown=False,
            streamable=False,
        )

    errors = _find_errors(
        dataframe=polars_frame,
        schema=schema,
        columns=columns,
        allow_missing_columns=allow_missing_columns,
        allow_superfluous_columns=allow_superfluous_columns,
        mode=mode,
        engine=engine,
        frame_schema=current_schema,
    )
    if errors:
        raise DataFrameValidationError(errors=errors, model=schema)

    return polars_frame
