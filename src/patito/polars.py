"""Logic related to the wrapping of the polars data frame library."""

from __future__ import annotations

import io
from collections.abc import (
    Awaitable,
    Callable,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from typing import (
    TYPE_CHECKING,
    Any,
    Generic,
    Literal,
    TypeVar,
    cast,
    overload,
)

import polars as pl
from polars.lazyframe.in_process import InProcessQuery
from pydantic import AliasChoices, AliasGenerator, AliasPath, create_model

from patito._pydantic.column_info import ColumnInfo
from patito.exceptions import MultipleRowsReturned, RowDoesNotExist

if TYPE_CHECKING:
    import numpy as np
    from polars._typing import EngineType, IntoExpr

    from patito.pydantic import Model
    from patito.validators import ValidationMode

_POLARS_MAJOR_VERSION = int(pl.__version__.split(".")[0])


def _contains_struct(dtype: Any) -> bool:
    """Return True if dtype is a Struct or a List containing a Struct."""
    if isinstance(dtype, pl.Struct):
        return True
    if isinstance(dtype, pl.List):
        return _contains_struct(dtype.inner)
    return False


def _cast_struct_expr(
    expr: pl.Expr, current: pl.DataType, target: pl.DataType
) -> pl.Expr:
    """Align struct fields by name while keeping strict leaf value casts."""
    if isinstance(target, pl.Struct) and isinstance(current, pl.Struct):
        current_fields = {f.name: f.dtype for f in current.fields}
        field_exprs = [
            (
                _cast_struct_expr(
                    expr.struct.field(field.name),
                    current_fields[field.name],
                    field.dtype,
                ).alias(field.name)
                if field.name in current_fields
                else pl.lit(None, dtype=field.dtype).alias(field.name)
            )
            for field in target.fields
        ]
        return (
            pl.when(expr.is_null())
            .then(pl.lit(None, dtype=target))
            .otherwise(pl.struct(field_exprs))
        )
    if (
        isinstance(target, pl.List)
        and isinstance(current, pl.List)
        and current.inner is not None
        and target.inner is not None
    ):
        return expr.list.eval(
            _cast_struct_expr(pl.element(), current.inner, target.inner)
        )
    return expr.cast(target, strict=True)


def _get_alias_func(model: type[Model]) -> Callable[[str], str] | None:
    """Return the column-name alias function configured on ``model``, if any."""
    alias_gen = model.model_config.get("alias_generator")
    if alias_gen is None:
        return None
    if isinstance(alias_gen, AliasGenerator):
        return alias_gen.validation_alias or alias_gen.alias  # type: ignore[return-value]
    return alias_gen  # type: ignore[no-any-return]


def _prepare_stream_for_peek(
    stream: Any, peek_fn: Callable[[Any], list[str]]
) -> tuple[list[str], Any]:
    """Peek column names from a file-like object and return a readable replacement."""
    if callable(getattr(stream, "seekable", None)) and stream.seekable():
        pos = stream.tell()
        raw_cols = peek_fn(stream)
        stream.seek(pos)
        return raw_cols, stream
    data = stream.read()
    buf: io.BytesIO | io.StringIO = (
        io.BytesIO(data) if isinstance(data, (bytes, bytearray)) else io.StringIO(data)
    )
    raw_cols = peek_fn(buf)
    buf.seek(0)
    return raw_cols, buf


def _prepare_csv_args(
    model: type[Model],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    *,
    is_scan: bool,
) -> tuple[
    tuple[Any, ...],
    dict[str, Any],
    bool,
    bool,
    list[str],
    Callable[[str], str] | None,
]:
    """Prepare CSV arguments for model-aware ``read_csv`` and ``scan_csv``."""
    non_derived_cols = [c for c in model.columns if c not in model.derived_columns]
    if "schema" not in kwargs and "dtypes" not in kwargs:
        kwargs.setdefault("schema_overrides", model.dtypes)
    has_header = bool(kwargs.get("has_header", True))
    rename_headerless = (
        not has_header and "columns" not in kwargs and "new_columns" not in kwargs
    )
    overrides = kwargs.get("schema_overrides")
    if rename_headerless and isinstance(overrides, Mapping):
        col_start = 0 if _POLARS_MAJOR_VERSION >= 2 else 1
        col_positions = {
            name: f"column_{i + col_start}" for i, name in enumerate(non_derived_cols)
        }
        kwargs["schema_overrides"] = {
            col_positions.get(col, col): dtype
            for col, dtype in overrides.items()
            if col not in model.derived_columns
        }

    alias_func = _get_alias_func(model)
    overrides = kwargs.get("schema_overrides")
    if has_header and alias_func is not None and isinstance(overrides, Mapping):
        source = args[0] if args else kwargs.get("source")
        header_kwargs = {
            k: v
            for k, v in kwargs.items()
            if k
            not in {
                "source",
                "schema_overrides",
                "schema",
                "dtypes",
                "n_rows",
                "columns",
                "new_columns",
            }
        }

        def _peek_columns(src: Any) -> list[str]:
            if is_scan:
                return pl.scan_csv(src, **header_kwargs).collect_schema().names()
            return pl.read_csv(src, n_rows=0, **header_kwargs).columns

        def _replace_source(new_source: Any) -> None:
            nonlocal args
            if args:
                args = (new_source, *args[1:])
            else:
                kwargs["source"] = new_source

        if hasattr(source, "read"):
            raw_cols, new_source = _prepare_stream_for_peek(source, _peek_columns)
            if new_source is not source:
                _replace_source(new_source)
        elif isinstance(source, (list, tuple)) and source:
            first_cols: list[str] = []
            new_items: list[Any] = []
            changed = False
            for idx, item in enumerate(source):
                if hasattr(item, "read"):
                    cols, replacement = _prepare_stream_for_peek(item, _peek_columns)
                    if idx == 0:
                        first_cols = cols
                    if replacement is not item:
                        changed = True
                    new_items.append(replacement)
                else:
                    if idx == 0:
                        first_cols = _peek_columns(item)
                    new_items.append(item)
            raw_cols = first_cols
            if changed:
                _replace_source(new_items)
        else:
            raw_cols = _peek_columns(source)

        mapped_overrides = {}
        for raw_col in raw_cols:
            if raw_col in overrides:
                mapped_overrides[raw_col] = overrides[raw_col]
            elif (aliased := alias_func(raw_col)) in overrides:
                mapped_overrides[raw_col] = overrides[aliased]
        kwargs["schema_overrides"] = mapped_overrides

    return args, kwargs, has_header, rename_headerless, non_derived_cols, alias_func


def _require_model(frame: DataFrame[Any] | LazyFrame[Any], method_name: str) -> None:
    """Raise TypeError when a model-dependent method is invoked without a model."""
    if not hasattr(frame, "model"):
        raise TypeError(
            f"You must invoke {frame.__class__.__name__}.set_model() "
            f"before invoking {frame.__class__.__name__}.{method_name}()."
        )


DF = TypeVar("DF", bound="DataFrame")
LDF = TypeVar("LDF", bound="LazyFrame")
ModelType = TypeVar("ModelType", bound="Model")
OtherModelType = TypeVar("OtherModelType", bound="Model")
T = TypeVar("T")


class ModelGenerator(Iterator[ModelType], Generic[ModelType]):
    """An iterator that can be converted to a list."""

    def __init__(self, iterator: Iterator[ModelType]) -> None:
        """Construct a ModelGenerator from an iterator."""
        self._iterator = iterator

    def to_list(self) -> list[ModelType]:
        """Convert iterator to list."""
        return list(self)

    def __next__(self) -> ModelType:  # noqa: D105
        return next(self._iterator)

    def __iter__(self) -> Iterator[ModelType]:  # noqa: D105
        return self


class _PatitoInProcessQuery(InProcessQuery, Generic[ModelType]):
    """InProcessQuery wrapper preserving Patito DataFrame subclass on fetch."""

    def __init__(
        self,
        ipq: InProcessQuery,
        wrap: Callable[[pl.DataFrame], DataFrame[ModelType]],
    ) -> None:
        super().__init__(ipq._inner)
        self._ipq = ipq
        self._wrap = wrap

    def cancel(self) -> None:
        self._ipq.cancel()

    def fetch(self) -> DataFrame[ModelType] | None:
        if (out := self._ipq.fetch()) is not None:
            return self._wrap(out)
        return None

    def fetch_blocking(self) -> DataFrame[ModelType]:
        return self._wrap(self._ipq.fetch_blocking())


class _GeventDataFrameResultWrapper(Generic[ModelType]):
    """Wrapper around Polars gevent async result returning a Patito DataFrame."""

    def __init__(
        self,
        inner: Any,
        wrap: Callable[[pl.DataFrame], DataFrame[ModelType]],
    ) -> None:
        self._inner = inner
        self._wrap = wrap

    @property
    def result(self) -> Any:
        """Expose underlying gevent AsyncResult for compatibility with ``gevent.wait``."""
        return self._inner.result

    def get(
        self,
        block: bool = True,
        timeout: float | int | None = None,
    ) -> DataFrame[ModelType]:
        return self._wrap(self._inner.get(block=block, timeout=timeout))


class LazyFrame(pl.LazyFrame, Generic[ModelType]):
    """A sub-class of ``polars.LazyFrame`` with additional ``Model`` functionality."""

    model: type[ModelType]

    def __init__(
        self,
        data: Any = None,
        schema: Any = None,
        *,
        schema_overrides: Any = None,
        strict: bool = True,
        orient: Any = None,
        infer_schema_length: int | None = 100,
        nan_to_null: bool = False,
        **kwargs: Any,
    ) -> None:
        """Construct a Patito LazyFrame from data or an existing polars LazyFrame."""
        if isinstance(data, pl.LazyFrame):
            if (
                schema is not None
                or schema_overrides is not None
                or orient is not None
                or kwargs
            ):
                raise ValueError(
                    "Cannot specify 'schema', 'schema_overrides', or 'orient' "
                    "when constructing LazyFrame from an existing polars.LazyFrame."
                )
            self._ldf = data._ldf
            return
        super().__init__(
            data=data,
            schema=schema,
            schema_overrides=schema_overrides,
            strict=strict,
            orient=orient,
            infer_schema_length=infer_schema_length,
            nan_to_null=nan_to_null,
            **kwargs,
        )

    def set_model(self, model: type[OtherModelType]) -> LazyFrame[OtherModelType]:
        """Associate a given patito ``Model`` with the lazyframe.

        The model schema is used by methods that depend on a model being associated with
        the given lazyframe such as :ref:`LazyFrame.validate() <LazyFrame.validate>`
        and :ref:`LazyFrame.get() <LazyFrame.get>`.

        ``LazyFrame(...).set_model(Model)`` is equivalent to ``Model.LazyFrame(...)``.

        Args:
            model (Model): Sub-class of ``patito.Model`` declaring the schema of the
                lazyframe.

        Returns:
            LazyFrame[Model]: Returns the same lazyframe, but with an attached model
            that is required for certain model-specific lazyframe methods to work.

        Examples:
            >>> from typing_extensions import Literal
            >>> import patito as pt
            >>> import polars as pl
            >>> class SchoolClass(pt.Model):
            ...     year: int = pt.Field(dtype=pl.UInt16)
            ...     letter: Literal["A", "B"] = pt.Field(dtype=pl.Categorical)
            ...
            >>> classes = pt.LazyFrame(
            ...     {"year": [1, 1, 2, 2], "letter": list("ABAB")}
            ... ).set_model(SchoolClass)
            >>> casted_classes = classes.cast().validate()
            >>> casted_classes.collect()
            shape: (4, 2)
            ┌──────┬────────┐
            │ year ┆ letter │
            │ ---  ┆ ---    │
            │ u16  ┆ cat    │
            ╞══════╪════════╡
            │ 1    ┆ A      │
            │ 1    ┆ B      │
            │ 2    ┆ A      │
            │ 2    ┆ B      │
            └──────┴────────┘

        """
        return model.LazyFrame._from_pyldf(self._ldf)  # type: ignore

    def _wrap_collected(self, df: pl.DataFrame) -> DataFrame[ModelType]:
        """Wrap a collected Polars DataFrame in the associated DataFrame subclass."""
        if getattr(self, "model", False):
            return cast(DataFrame[ModelType], self.model.DataFrame._from_pydf(df._df))
        return cast(DataFrame[ModelType], DataFrame._from_pydf(df._df))

    @overload
    def collect(
        self,
        *args: Any,
        background: Literal[False] = False,
        **kwargs: Any,
    ) -> DataFrame[ModelType]: ...

    @overload
    def collect(
        self,
        *args: Any,
        background: Literal[True],
        **kwargs: Any,
    ) -> _PatitoInProcessQuery[ModelType]: ...

    @overload
    def collect(
        self,
        *args: Any,
        background: bool,
        **kwargs: Any,
    ) -> DataFrame[ModelType] | _PatitoInProcessQuery[ModelType]: ...

    def collect(
        self,
        *args: Any,
        background: bool = False,
        **kwargs: Any,
    ) -> DataFrame[ModelType] | _PatitoInProcessQuery[ModelType]:
        """Collect into a Patito DataFrame.

        See documentation of ``polars.LazyFrame.collect`` for full description of
        parameters. When ``background=True``, returns an ``InProcessQuery`` whose
        ``fetch()`` and ``fetch_blocking()`` return a Patito DataFrame.
        """
        result: Any = (
            super().collect(*args, background=True, **kwargs)
            if background
            else super().collect(*args, background=False, **kwargs)
        )
        if isinstance(result, pl.DataFrame):
            return self._wrap_collected(result)
        return _PatitoInProcessQuery(result, self._wrap_collected)

    @overload
    def collect_async(
        self,
        *,
        gevent: Literal[False] = False,
        **kwargs: Any,
    ) -> Awaitable[DataFrame[ModelType]]: ...

    @overload
    def collect_async(
        self,
        *,
        gevent: Literal[True],
        **kwargs: Any,
    ) -> _GeventDataFrameResultWrapper[ModelType]: ...

    def collect_async(
        self,
        *,
        gevent: bool = False,
        **kwargs: Any,
    ) -> Awaitable[DataFrame[ModelType]] | _GeventDataFrameResultWrapper[ModelType]:
        """Asynchronously collect into a Patito DataFrame.

        Schedules execution immediately (matching ``polars.LazyFrame.collect_async``)
        so multiple concurrent calls execute in parallel.
        """
        if gevent:
            inner_gevent = super().collect_async(gevent=True, **kwargs)
            return _GeventDataFrameResultWrapper(inner_gevent, self._wrap_collected)

        inner = super().collect_async(gevent=False, **kwargs)

        async def _collect() -> DataFrame[ModelType]:
            return self._wrap_collected(await inner)

        return _collect()

    def _collect_eager(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> DataFrame[ModelType]:  # pragma: no cover
        """Collect an internal eager operation while preserving the DataFrame subclass."""
        df: pl.DataFrame = super()._collect_eager(*args, **kwargs)  # type: ignore[misc]
        return self._wrap_collected(df)

    def as_polars(self) -> pl.LazyFrame:
        """Convert patito lazyframe to a plain polars lazyframe."""
        return pl.LazyFrame._from_pyldf(self._ldf)

    def validate(
        self: LDF,
        columns: Sequence[str] | None = None,
        allow_missing_columns: bool = False,
        allow_superfluous_columns: bool = False,
        drop_superfluous_columns: bool = False,
        mode: ValidationMode = "full",
        engine: EngineType = "auto",
    ) -> LDF:
        """Validate the schema and content of the lazyframe.

        You must invoke ``.set_model()`` before invoking ``.validate()`` in order
        to specify how the lazyframe should be validated.

        Args:
            columns: Optional list of columns to validate.
            allow_missing_columns: If True, missing columns will not be considered an error.
            allow_superfluous_columns: If True, additional columns will not be considered an error.
            drop_superfluous_columns: If True, drop columns not in the model before validation.
            mode: Validation mode: ``"full"`` (default), ``"schema_only"``, or ``"deferred"``.
            engine: Execution engine forwarded to ``polars.collect_all``.

        Returns:
            LazyFrame[Model]: The validated (and possibly transformed) patito lazyframe.

        Raises:
            patito.exceptions.DataFrameValidationError: If the lazyframe does not match
                the specified schema.
            TypeError: If ``LazyFrame.set_model()`` has not been invoked prior to
                validation.

        """
        _require_model(self, "validate")
        return cast(
            LDF,
            self.model.validate(
                dataframe=self,
                columns=columns,
                allow_missing_columns=allow_missing_columns,
                allow_superfluous_columns=allow_superfluous_columns,
                drop_superfluous_columns=drop_superfluous_columns,
                mode=mode,
                engine=engine,
            ),
        )

    def drop(
        self: LDF,
        columns: Any = None,
        *more_columns: Any,
        strict: bool = True,
    ) -> LDF:
        """Drop one or more columns from the lazyframe.

        If no columns are provided then all columns `not` specified by the associated
        patito model, for instance set with
        :ref:`LazyFrame.set_model <LazyFrame.set_model>`, are dropped.

        Args:
            columns: A single column name, selector, or iterable of column names to
                drop. If not specified (and no extra positional arguments are passed),
                all columns *not* specified by the associated model will be dropped.
            *more_columns: Additional column names, selectors, or iterables to drop.
            strict: Validate that all column names exist in the current schema.

        Returns:
            LazyFrame[Model]: New lazyframe without the specified columns.

        """
        if columns is None:
            if more_columns:
                raise TypeError("Column name cannot be None.")
            _require_model(self, "drop")
            model_columns = set(self.model.columns)
            extra = [
                col for col in self.collect_schema().names() if col not in model_columns
            ]
            if not extra:
                return self
            return cast(LDF, super().drop(extra, strict=strict))
        return cast(LDF, super().drop(columns, *more_columns, strict=strict))

    def fill_null(
        self: LDF,
        value: Any | None = None,
        strategy: Literal[
            "forward", "backward", "min", "max", "mean", "zero", "one", "defaults"
        ]
        | None = None,
        limit: int | None = None,
        *,
        matches_supertype: bool = True,
    ) -> LDF:
        """Fill null values using a filling strategy, literal, or ``Expr``.

        If ``"defaults"`` is provided as the strategy, the model fields with default
        values are used to fill missing values lazily.

        Args:
            value: Value used to fill null values.
            strategy: Accepts the same arguments as ``polars.LazyFrame.fill_null`` in
                addition to ``"defaults"`` which will use the field's default value if
                provided.
            limit: The number of consecutive null values to forward/backward fill.
                Only valid if ``strategy`` is ``"forward"`` or ``"backward"``.
            matches_supertype: Fill all matching supertype of the fill ``value``.

        Returns:
            LazyFrame[Model]: A new lazyframe with nulls filled according to ``strategy``.

        """
        if strategy != "defaults":
            return cast(
                LDF,
                super().fill_null(
                    value=value,
                    strategy=strategy,
                    limit=limit,
                    matches_supertype=matches_supertype,
                ),
            )
        _require_model(self, "fill_null")
        defaults = self.model.defaults
        if not defaults:
            return self
        schema_names = set(self.collect_schema().names())
        dtypes = self.model.dtypes
        return self.with_columns(
            [
                (
                    pl.col(column).fill_null(pl.lit(default_value, dtypes[column]))
                    if column in schema_names
                    else pl.lit(default_value, dtypes[column]).alias(column)
                )
                for column, default_value in defaults.items()
            ]
        )

    def get(self, predicate: pl.Expr | None = None) -> ModelType:
        """Fetch the single row that matches the given polars predicate.

        Executes ``.head(2).collect()`` so unselective predicates never materialize
        an entire large scan into memory.

        Args:
            predicate: A polars expression defining the criteria of the filter.

        Returns:
            Model: A pydantic-derived base model representing the given row.

        Raises:
            RowDoesNotExist: If zero rows evaluate to true for the given predicate.
            MultipleRowsReturned: If more than one row evaluates to true for the given
                predicate.

        """
        lf = self if predicate is None else self.filter(predicate)
        rows = lf.head(2).collect()
        if rows.height == 0:
            raise RowDoesNotExist(f"{self.__class__.__name__}.get() yielded 0 rows.")
        if rows.height > 1:
            raise MultipleRowsReturned(
                f"{self.__class__.__name__}.get() yielded more than 1 row."
            )
        if hasattr(self, "model"):
            return self.model.from_row(rows)
        return rows._pydantic_model().from_row(rows)  # type: ignore[return-value]

    def iter_models(
        self, validate_df: bool = True, validate_model: bool = False
    ) -> ModelGenerator[ModelType]:
        """Validate, collect, and iterate over rows in the lazyframe as pydantic models.

        Uses deferred validation so the lazy query plan is scanned only once.

        Args:
            validate_df: If set to ``True``, the lazyframe will be validated before
                collecting and making models out of each row.
            validate_model: If set to ``True``, each model will be validated when
                constructing.

        Yields:
            Model: A pydantic-derived model representing the given row.

        Raises:
            TypeError: If ``LazyFrame.set_model()`` has not been invoked prior to
                iteration.

        """
        _require_model(self, "iter_models")
        lf = (
            self.validate(drop_superfluous_columns=True, mode="deferred")
            if validate_df
            else self
        )
        return lf.collect().iter_models(
            validate_df=False, validate_model=validate_model
        )

    def derive(self: LDF, columns: list[str] | None = None) -> LDF:
        """Populate columns which have ``pt.Field(derived_from=...)`` definitions.

        If a column field on the data frame model has ``patito.Field(derived_from=...)``
        specified, the given value will be used to define the column. If
        ``derived_from`` is set to a string, the column will be derived from the given
        column name. Alternatively, an arbitrary polars expression can be given, the
        result of which will be used to populate the column values.

        Args:
            columns: Optionally, a list of column names to derive. If not provided, all
                columns are used.

        Returns:
            LazyFrame[Model]: A new lazyframe where all derivable columns are provided.

        Raises:
            TypeError: If ``LazyFrame.set_model()`` has not been invoked, or if the
                ``derived_from`` parameter of ``patito.Field`` is given as something
                other than a string or polars expression.
            ValueError: If circular ``derived_from`` dependencies are detected.

        Examples:
            >>> import patito as pt
            >>> import polars as pl
            >>> class Foo(pt.Model):
            ...     bar: int = pt.Field(derived_from="foo")
            ...     double_bar: int = pt.Field(derived_from=2 * pl.col("bar"))
            ...
            >>> Foo.LazyFrame({"foo": [1, 2]}).derive().collect()
            shape: (2, 3)
            ┌─────┬────────────┬─────┐
            │ bar ┆ double_bar ┆ foo │
            │ --- ┆ ---        ┆ --- │
            │ i64 ┆ i64        ┆ i64 │
            ╞═════╪════════════╪═════╡
            │ 1   ┆ 2          ┆ 1   │
            │ 2   ┆ 4          ┆ 2   │
            └─────┴────────────┴─────┘

        """
        _require_model(self, "derive")
        derived_set = self.model.derived_columns
        to_derive = (
            [c for c in self.model.columns if c in derived_set]
            if columns is None
            else list(columns)
        )
        if not to_derive:
            return self

        props = self.model._schema_properties()
        original_columns = self.collect_schema().names()
        original_col_set = set(original_columns)
        derived: set[str] = set()
        visiting: set[str] = set()
        column_infos = self.model.column_infos

        for column_name in to_derive:
            if column_name not in derived:
                self = self._derive_column(
                    self,
                    column_name,
                    column_infos,
                    original_col_set=original_col_set,
                    derived=derived,
                    visiting=visiting,
                )

        available_columns = original_col_set.union(derived.intersection(to_derive))
        out_cols = [
            x for x in props if x in available_columns
        ]  # ensure that model columns are first and in the correct order
        out_cols += [
            x
            for x in dict.fromkeys([*original_columns, *to_derive])
            if x in available_columns and x not in out_cols
        ]  # collect columns originally in data frame that are not in the model and append to end of df
        return self.select(out_cols)

    def _derive_column(
        self,
        lf: LDF,
        column_name: str,
        column_infos: Mapping[str, ColumnInfo],
        *,
        original_col_set: set[str],
        derived: set[str],
        visiting: set[str],
    ) -> LDF:
        if column_name in derived:
            return lf
        col_info = column_infos.get(column_name)
        if col_info is None or col_info.derived_from is None:
            return lf
        if column_name in visiting:
            raise ValueError(
                f"Circular derived_from dependency involving column '{column_name}'."
            )

        visiting.add(column_name)
        try:
            derived_from = col_info.derived_from
            dtype = self.model.dtypes[column_name]

            if isinstance(derived_from, str):
                if derived_from != column_name and derived_from not in derived:
                    lf = self._derive_column(
                        lf,
                        derived_from,
                        column_infos,
                        original_col_set=original_col_set,
                        derived=derived,
                        visiting=visiting,
                    )
                lf = lf.with_columns(
                    pl.col(derived_from).cast(dtype).alias(column_name)
                )
            elif isinstance(derived_from, pl.Expr):
                for root_col in derived_from.meta.root_names():
                    if root_col == column_name and root_col in original_col_set:
                        continue
                    lf = self._derive_column(
                        lf,
                        root_col,
                        column_infos,
                        original_col_set=original_col_set,
                        derived=derived,
                        visiting=visiting,
                    )
                lf = lf.with_columns(derived_from.cast(dtype).alias(column_name))
            else:
                raise TypeError(
                    f"Can not derive dataframe column from type {type(derived_from)}."
                )
            derived.add(column_name)
        finally:
            visiting.discard(column_name)
        return lf

    def unalias(self: LDF) -> LDF:
        """Un-aliases column names using information from pydantic validation_alias.

        In order of preference - model field name then validation_aliases in order of occurrence.

        limitation - AliasChoice validation type only supports selecting a single element of an array.

        Returns:
            LazyFrame[Model]: A lazyframe with columns normalized to model names.

        Raises:
            TypeError: If ``LazyFrame.set_model()`` has not been invoked.

        """
        _require_model(self, "unalias")
        if not any(fi.validation_alias for fi in self.model.model_fields.values()):
            return self
        schema_names = set(self.collect_schema().names())
        exprs = []

        def to_expr(va: str | AliasPath | AliasChoices) -> pl.Expr | None:
            if isinstance(va, str):
                return pl.col(va) if va in schema_names else None
            elif isinstance(va, AliasPath):
                if len(va.path) != 2 or not isinstance(va.path[1], int):
                    raise NotImplementedError(
                        f"TODO figure out how this AliasPath behaves ({va})"
                    )
                return (
                    pl.col(str(va.path[0])).list.get(va.path[1], null_on_oob=True)
                    if va.path[0] in schema_names
                    else None
                )
            elif isinstance(va, AliasChoices):
                local_expr: pl.Expr | None = None
                for choice in va.choices:
                    if (part := to_expr(choice)) is not None:
                        local_expr = (
                            local_expr.fill_null(value=part)
                            if local_expr is not None
                            else part
                        )
                return local_expr
            else:
                raise NotImplementedError(f"unknown validation_alias type {va}")

        for name, field_info in self.model.model_fields.items():
            if field_info.validation_alias is None:
                if name in schema_names:
                    exprs.append(pl.col(name))
            else:
                expr = to_expr(field_info.validation_alias)
                if name in schema_names:
                    if expr is None:
                        exprs.append(pl.col(name))
                    else:
                        exprs.append(pl.col(name).fill_null(value=expr))
                elif expr is not None:
                    exprs.append(expr.alias(name))

        return self.select(exprs)

    def cast(
        self: LDF, strict: bool = False, columns: Sequence[str] | None = None
    ) -> LDF:
        """Cast columns to `dtypes` specified by the associated Patito model.

        Args:
            strict: If set to ``False``, columns which are technically compliant with
                the specified field type, will not be casted. For example, a column
                annotated with ``int`` is technically compliant with ``pl.UInt8``, even
                if ``pl.Int64`` is the default dtype associated with ``int``-annotated
                fields. If ``strict`` is set to ``True``, the resulting dtypes will
                be forced to the default dtype associated with each python type.
            columns: Optionally, a list of column names to cast. If not provided, all
                columns are casted.

        Returns:
            LazyFrame[Model]: A lazyframe with columns casted to the correct dtypes.

        Raises:
            TypeError: If ``LazyFrame.set_model()`` has not been invoked.

        Examples:
            Create a simple model:

            >>> import patito as pt
            >>> import polars as pl
            >>> class Product(pt.Model):
            ...     name: str
            ...     cent_price: int = pt.Field(dtype=pl.UInt16)
            ...

            Now we can use this model to cast some simple data:

            >>> Product.LazyFrame({"name": ["apple"], "cent_price": ["8"]}).cast().collect()
            shape: (1, 2)
            ┌───────┬────────────┐
            │ name  ┆ cent_price │
            │ ---   ┆ ---        │
            │ str   ┆ u16        │
            ╞═══════╪════════════╡
            │ apple ┆ 8          │
            └───────┴────────────┘

        """
        _require_model(self, "cast")
        column_infos = self.model.column_infos
        valid_dtypes = self.model.valid_dtypes
        default_dtypes = self.model.dtypes
        schema = self.collect_schema()
        target_columns = set(columns) if columns is not None else set(schema.names())
        exprs: list[pl.Expr] = []
        for column, current_dtype in schema.items():
            if (column not in target_columns) or (column not in column_infos):
                continue
            if column_infos[column].dtype is not None:
                target_dtype = default_dtypes[column]
                if not strict and current_dtype == target_dtype:
                    continue
                if not strict and _contains_struct(target_dtype):
                    exprs.append(
                        _cast_struct_expr(
                            pl.col(column), current_dtype, target_dtype
                        ).alias(column)
                    )
                else:
                    exprs.append(pl.col(column).cast(target_dtype, strict=True))
            elif not strict and current_dtype in valid_dtypes[column]:
                continue
            else:
                target_dtype = default_dtypes[column]
                if not strict and _contains_struct(target_dtype):
                    exprs.append(
                        _cast_struct_expr(
                            pl.col(column), current_dtype, target_dtype
                        ).alias(column)
                    )
                else:
                    exprs.append(pl.col(column).cast(target_dtype, strict=True))
        if not exprs:
            return self
        return self.with_columns(exprs)

    @classmethod
    def from_existing(cls: type[LDF], lf: pl.LazyFrame) -> LDF:
        """Construct a patito.LazyFrame object from an existing polars.LazyFrame object.

        Args:
            lf: Existing ``polars.LazyFrame`` to wrap.

        Returns:
            LazyFrame[Model]: A Patito lazyframe sharing the underlying logical plan.

        Raises:
            TypeError: If ``lf`` is not a ``polars.LazyFrame``.

        """
        if not isinstance(lf, pl.LazyFrame):
            raise TypeError(
                f"{cls.__name__}.from_existing() expects a polars.LazyFrame, "
                f"got {type(lf)}."
            )
        if getattr(cls, "model", False):
            return cls.model.LazyFrame._from_pyldf(lf._ldf)  # type: ignore[return-value]
        return cast(LDF, cls._from_pyldf(lf._ldf))

    @classmethod
    def scan_csv(cls: type[LDF], *args: Any, **kwargs: Any) -> LDF:
        """Lazily scan CSV and apply correct column names, dtypes, and derivations.

        If any fields have ``derived_from`` specified, the given expression will be used
        to populate the given column(s).

        Args:
            *args: All positional arguments are forwarded to ``polars.scan_csv``.
            **kwargs: All keyword arguments are forwarded to ``polars.scan_csv``.

        Returns:
            LazyFrame[Model]: A lazyframe representing the given CSV data.

        """
        if not getattr(cls, "model", False):
            return cast(LDF, cls._from_pyldf(pl.scan_csv(*args, **kwargs)._ldf))

        (
            args,
            kwargs,
            has_header,
            rename_headerless,
            non_derived_cols,
            alias_func,
        ) = _prepare_csv_args(cls.model, args, kwargs, is_scan=True)
        raw_lf = pl.scan_csv(*args, **kwargs)
        if rename_headerless:
            raw_cols = raw_lf.collect_schema().names()
            raw_lf = raw_lf.rename(dict(zip(raw_cols, non_derived_cols)))
        elif has_header and alias_func is not None:
            raw_cols = raw_lf.collect_schema().names()
            raw_lf = raw_lf.rename({col: alias_func(col) for col in raw_cols})

        lf = cls.model.LazyFrame._from_pyldf(raw_lf._ldf)
        if cls.model.derived_columns:
            return cast(LDF, lf.derive())
        # Keep column ordering consistent with DataFrame.read_csv when headers exist.
        if has_header:
            lf_cols = lf.collect_schema().names()
            present = set(lf_cols)
            ordered = [c for c in cls.model.columns if c in present]
            ordered += [c for c in lf_cols if c not in ordered]
            return cast(LDF, lf.select(ordered))
        return cast(LDF, lf)

    @classmethod
    def scan_parquet(cls: type[LDF], *args: Any, **kwargs: Any) -> LDF:
        """Lazily scan Parquet file(s) and wrap in the model-aware LazyFrame.

        Args:
            *args: Positional arguments forwarded to ``polars.scan_parquet``.
            **kwargs: Keyword arguments forwarded to ``polars.scan_parquet``.

        Returns:
            LazyFrame[Model]: A lazyframe representing the scanned Parquet dataset.

        """
        raw_lf = pl.scan_parquet(*args, **kwargs)
        if getattr(cls, "model", False):
            lf = cls.model.LazyFrame._from_pyldf(raw_lf._ldf)
            return cast(LDF, lf.derive() if cls.model.derived_columns else lf)
        return cast(LDF, cls._from_pyldf(raw_lf._ldf))

    @classmethod
    def scan_ndjson(cls: type[LDF], *args: Any, **kwargs: Any) -> LDF:
        """Lazily scan NDJSON file(s) and apply model dtypes, aliases, and derivations.

        Args:
            *args: Positional arguments forwarded to ``polars.scan_ndjson``.
            **kwargs: Keyword arguments forwarded to ``polars.scan_ndjson``.

        Returns:
            LazyFrame[Model]: A lazyframe representing the scanned NDJSON dataset.

        """
        if not getattr(cls, "model", False):
            return cast(LDF, cls._from_pyldf(pl.scan_ndjson(*args, **kwargs)._ldf))

        alias_func = _get_alias_func(cls.model)
        raw_cols: list[str] | None = None
        if kwargs.get("schema_overrides") is None and kwargs.get("schema") is None:
            derived = cls.model.derived_columns
            base_overrides = {
                col: dtype
                for col, dtype in cls.model.dtypes.items()
                if col not in derived
            }
            if alias_func is not None:
                raw_cols = pl.scan_ndjson(*args, **kwargs).collect_schema().names()
                mapped: dict[str, Any] = {}
                for raw_col in raw_cols:
                    if raw_col in base_overrides:
                        mapped[raw_col] = base_overrides[raw_col]
                    elif (aliased := alias_func(raw_col)) in base_overrides:
                        mapped[raw_col] = base_overrides[aliased]
                kwargs["schema_overrides"] = mapped
            else:
                kwargs["schema_overrides"] = base_overrides

        raw_lf = pl.scan_ndjson(*args, **kwargs)
        if alias_func is not None:
            if raw_cols is None:
                raw_cols = raw_lf.collect_schema().names()
            raw_lf = raw_lf.rename({col: alias_func(col) for col in raw_cols})
        lf = cls.model.LazyFrame._from_pyldf(raw_lf._ldf)
        return cast(LDF, lf.derive() if cls.model.derived_columns else lf)

    @classmethod
    def scan_ipc(cls: type[LDF], *args: Any, **kwargs: Any) -> LDF:
        """Lazily scan Arrow IPC file(s) and wrap in the model-aware LazyFrame.

        Args:
            *args: Positional arguments forwarded to ``polars.scan_ipc``.
            **kwargs: Keyword arguments forwarded to ``polars.scan_ipc``.

        Returns:
            LazyFrame[Model]: A lazyframe representing the scanned Arrow IPC dataset.

        """
        raw_lf = pl.scan_ipc(*args, **kwargs)
        if getattr(cls, "model", False):
            lf = cls.model.LazyFrame._from_pyldf(raw_lf._ldf)
            return cast(LDF, lf.derive() if cls.model.derived_columns else lf)
        return cast(LDF, cls._from_pyldf(raw_lf._ldf))

    # --- Type annotation & subclass preservation overrides ---
    def clear(self: LDF, n: int = 0) -> LDF:  # noqa: D102
        return cast(LDF, self._from_pyldf(super().clear(n)._ldf))

    def filter(  # noqa: D102
        self: LDF,
        *predicates: Any,
        **constraints: Any,
    ) -> LDF:
        return cast(LDF, super().filter(*predicates, **constraints))

    def select(  # noqa: D102
        self: LDF,
        *exprs: IntoExpr | Iterable[IntoExpr],
        **named_exprs: IntoExpr,
    ) -> LDF:
        return cast(LDF, super().select(*exprs, **named_exprs))

    def with_columns(  # noqa: D102
        self: LDF,
        *exprs: IntoExpr | Iterable[IntoExpr],
        **named_exprs: IntoExpr,
    ) -> LDF:
        return cast(LDF, super().with_columns(*exprs, **named_exprs))

    def rename(  # noqa: D102
        self: LDF,
        mapping: Mapping[str, str] | Callable[[str], str],
        *,
        strict: bool = True,
        **kwargs: Any,
    ) -> LDF:
        return cast(LDF, super().rename(mapping, strict=strict, **kwargs))

    def sort(  # noqa: D102
        self: LDF,
        by: IntoExpr | Iterable[IntoExpr],
        *more_by: IntoExpr,
        **kwargs: Any,
    ) -> LDF:
        return cast(LDF, super().sort(by, *more_by, **kwargs))

    def limit(self: LDF, n: int = 5) -> LDF:  # noqa: D102
        return cast(LDF, super().limit(n))

    def head(self: LDF, n: int = 5) -> LDF:  # noqa: D102
        return cast(LDF, super().head(n))

    def tail(self: LDF, n: int = 5) -> LDF:  # noqa: D102
        return cast(LDF, super().tail(n))

    def slice(self: LDF, offset: int, length: int | None = None) -> LDF:  # noqa: D102
        return cast(LDF, super().slice(offset, length))

    def unique(  # noqa: D102
        self: LDF,
        subset: Any = None,
        **kwargs: Any,
    ) -> LDF:
        return cast(LDF, super().unique(subset=subset, **kwargs))

    def clone(self: LDF) -> LDF:  # noqa: D102
        return cast(LDF, super().clone())

    def cache(self: LDF) -> LDF:  # noqa: D102
        return cast(LDF, super().cache())


class DataFrame(pl.DataFrame, Generic[ModelType]):
    """A sub-class of polars.DataFrame with additional functionality related to Model.

    Two different methods are available for constructing model-aware data frames.
    Assume a simple model with two fields:

    >>> import patito as pt
    >>> class Product(pt.Model):
    ...     name: str
    ...     price_in_cents: int
    ...

    We can construct a data frame containing products and then associate the
    :code:`Product` model to the data frame using ``DataFrame.set_model``:

    >>> df = pt.DataFrame({"name": ["apple", "banana"], "price": [25, 61]}).set_model(
    ...     Product
    ... )

    Alternatively, we can use the custom :code:`Product.DataFrame` class which
    automatically associates the :code:`Product` model to the data frame at
    instantiation.

    >>> df = Product.DataFrame({"name": ["apple", "banana"], "price": [25, 61]})

    The :code:`df` data frame now has a set of model-aware methods such as as
    :ref:`Product.validate <DataFrame.validate>`.
    """

    model: type[ModelType]

    def lazy(self: DataFrame[ModelType]) -> LazyFrame[ModelType]:
        """Convert DataFrame into LazyFrame.

        See documentation of polars.DataFrame.lazy() for full description.

        Returns:
            A new LazyFrame object.

        """
        if getattr(self, "model", False):
            return self.model.LazyFrame._from_pyldf(super().lazy()._ldf)  # type: ignore

        return LazyFrame._from_pyldf(super().lazy()._ldf)  # type: ignore

    def set_model(self, model: type[OtherModelType]) -> DataFrame[OtherModelType]:
        """Associate a given patito ``Model`` with the dataframe.

        The model schema is used by methods that depend on a model being associated with
        the given dataframe such as :ref:`DataFrame.validate() <DataFrame.validate>`
        and :ref:`DataFrame.get() <DataFrame.get>`.

        ``DataFrame(...).set_model(Model)`` is equivalent with ``Model.DataFrame(...)``.

        Args:
            model (Model): Sub-class of ``patito.Model`` declaring the schema of the
                dataframe.

        Returns:
            DataFrame[Model]: Returns the same dataframe, but with an attached model
            that is required for certain model-specific dataframe methods to work.

        Examples:
            >>> from typing_extensions import Literal
            >>> import patito as pt
            >>> import polars as pl
            >>> class SchoolClass(pt.Model):
            ...     year: int = pt.Field(dtype=pl.UInt16)
            ...     letter: Literal["A", "B"] = pt.Field(dtype=pl.Categorical)
            ...
            >>> classes = pt.DataFrame(
            ...     {"year": [1, 1, 2, 2], "letter": list("ABAB")}
            ... ).set_model(SchoolClass)
            >>> classes
            shape: (4, 2)
            ┌──────┬────────┐
            │ year ┆ letter │
            │ ---  ┆ ---    │
            │ i64  ┆ str    │
            ╞══════╪════════╡
            │ 1    ┆ A      │
            │ 1    ┆ B      │
            │ 2    ┆ A      │
            │ 2    ┆ B      │
            └──────┴────────┘
            >>> casted_classes = classes.cast()
            >>> casted_classes
            shape: (4, 2)
            ┌──────┬────────┐
            │ year ┆ letter │
            │ ---  ┆ ---    │
            │ u16  ┆ cat    │
            ╞══════╪════════╡
            │ 1    ┆ A      │
            │ 1    ┆ B      │
            │ 2    ┆ A      │
            │ 2    ┆ B      │
            └──────┴────────┘
            >>> casted_classes.validate()

        """
        return cast(DataFrame[OtherModelType], model.DataFrame._from_pydf(self._df))

    def unalias(self: DF) -> DF:
        """Un-aliases column names using information from pydantic validation_alias.

        In order of preference - model field name then validation_aliases in order of occurrence

        limitation - AliasChoice validation type only supports selecting a single element of an array

        Returns:
            DataFrame[Model]: A dataframe with columns normalized to model names.

        """
        _require_model(self, "unalias")
        return cast(DF, self.lazy().unalias().collect())

    def cast(
        self: DF, strict: bool = False, columns: Sequence[str] | None = None
    ) -> DF:
        """Cast columns to `dtypes` specified by the associated Patito model.

        Args:
            strict: If set to ``False``, columns which are technically compliant with
                the specified field type, will not be casted. For example, a column
                annotated with ``int`` is technically compliant with ``pl.UInt8``, even
                if ``pl.Int64`` is the default dtype associated with ``int``-annotated
                fields. If ``strict`` is set to ``True``, the resulting dtypes will
                be forced to the default dtype associated with each python type.
            columns: Optionally, a list of column names to cast. If not provided, all
                columns are casted.

        Returns:
            DataFrame[Model]: A dataframe with columns casted to the correct dtypes.

        Examples:
            Create a simple model:

            >>> import patito as pt
            >>> import polars as pl
            >>> class Product(pt.Model):
            ...     name: str
            ...     cent_price: int = pt.Field(dtype=pl.UInt16)
            ...

            Now we can use this model to cast some simple data:

            >>> Product.DataFrame({"name": ["apple"], "cent_price": ["8"]}).cast()
            shape: (1, 2)
            ┌───────┬────────────┐
            │ name  ┆ cent_price │
            │ ---   ┆ ---        │
            │ str   ┆ u16        │
            ╞═══════╪════════════╡
            │ apple ┆ 8          │
            └───────┴────────────┘

        """
        _require_model(self, "cast")
        return cast(DF, self.lazy().cast(strict=strict, columns=columns).collect())

    def drop(
        self: DF,
        columns: Any = None,
        *more_columns: Any,
        strict: bool = True,
    ) -> DF:
        """Drop one or more columns from the dataframe.

        If ``columns`` is not provided then all columns `not` specified by the associated
        patito model, for instance set with
        :ref:`DataFrame.set_model <DataFrame.set_model>`, are dropped.

        Args:
            columns: A single column string name, selector, or iterable of strings,
                indicating which columns to drop. If not specified, all columns *not*
                specified by the associated dataframe model will be dropped.
            *more_columns: Additional column names, selectors, or iterables to drop.
            strict: Validate that all column names exist in the current schema.

        Returns:
            DataFrame[Model]: New dataframe without the specified columns.

        Examples:
            >>> import patito as pt
            >>> class Model(pt.Model):
            ...     column_1: int
            ...
            >>> Model.DataFrame({"column_1": [1, 2], "column_2": [3, 4]}).drop()
            shape: (2, 1)
            ┌──────────┐
            │ column_1 │
            │ ---      │
            │ i64      │
            ╞══════════╡
            │ 1        │
            │ 2        │
            └──────────┘

        """
        if columns is None:
            if more_columns:
                raise TypeError("Column name cannot be None.")
            _require_model(self, "drop")
            model_columns = set(self.model.columns)
            extra = [col for col in self.columns if col not in model_columns]
            if not extra:
                return self
            return cast(DF, self._from_pydf(super().drop(extra, strict=strict)._df))
        return cast(
            DF, self._from_pydf(super().drop(columns, *more_columns, strict=strict)._df)
        )

    def validate(
        self: DF,
        columns: Sequence[str] | None = None,
        allow_missing_columns: bool = False,
        allow_superfluous_columns: bool = False,
        drop_superfluous_columns: bool = False,
        mode: Literal["full", "schema_only"] = "full",
        engine: EngineType = "auto",
    ) -> DF:
        """Validate the schema and content of the dataframe.

        You must invoke ``.set_model()`` before invoking ``.validate()`` in order
        to specify how the dataframe should be validated.

        Args:
            columns: Optional list of columns to validate.
            allow_missing_columns: If True, missing columns will not be considered an error.
            allow_superfluous_columns: If True, additional columns will not be considered an error.
            drop_superfluous_columns: If True, drop columns not in the model before validation.
            mode: Validation mode: ``"full"`` (default) or ``"schema_only"``.
            engine: Execution engine forwarded to ``polars.collect_all``.

        Returns:
            DataFrame[Model]: The validated (and possibly transformed) patito dataframe.

        Raises:
            patito.exceptions.DataFrameValidationError: If the dataframe does not match the
                specified schema.

            TypeError: If ``DataFrame.set_model()`` has not been invoked prior to
                validation. Note that ``patito.Model.DataFrame`` automatically invokes
                ``DataFrame.set_model()`` for you.

        Examples:
            >>> import patito as pt


            >>> class Product(pt.Model):
            ...     product_id: int = pt.Field(unique=True)
            ...     temperature_zone: Literal["dry", "cold", "frozen"]
            ...     is_for_sale: bool
            ...

            >>> df = pt.DataFrame(
            ...     {
            ...         "product_id": [1, 1, 3],
            ...         "temperature_zone": ["dry", "dry", "oven"],
            ...     }
            ... ).set_model(Product)
            >>> try:
            ...     df.validate()
            ... except pt.DataFrameValidationError as exc:
            ...     print(exc)
            ...
            3 validation errors for Product
            is_for_sale
              Missing column (type=type_error.missingcolumns)
            product_id
              2 rows with duplicated values. (type=value_error.rowvalue)
            temperature_zone
              Rows with invalid values: {'oven'}. (type=value_error.rowvalue)

        """
        _require_model(self, "validate")
        return cast(
            DF,
            self.model.validate(
                dataframe=self,
                columns=columns,
                allow_missing_columns=allow_missing_columns,
                allow_superfluous_columns=allow_superfluous_columns,
                drop_superfluous_columns=drop_superfluous_columns,
                mode=mode,
                engine=engine,
            ),
        )

    def derive(self: DF, columns: list[str] | None = None) -> DF:
        """Populate columns which have ``pt.Field(derived_from=...)`` definitions.

        If a column field on the data frame model has ``patito.Field(derived_from=...)``
        specified, the given value will be used to define the column. If
        ``derived_from`` is set to a string, the column will be derived from the given
        column name. Alternatively, an arbitrary polars expression can be given, the
        result of which will be used to populate the column values.

        Returns:
            DataFrame[Model]: A new dataframe where all derivable columns are provided.

        Raises:
            TypeError: If the ``derived_from`` parameter of ``patito.Field`` is given
                as something else than a string or polars expression.

        Examples:
            >>> import patito as pt
            >>> import polars as pl
            >>> class Foo(pt.Model):
            ...     bar: int = pt.Field(derived_from="foo")
            ...     double_bar: int = pt.Field(derived_from=2 * pl.col("bar"))
            ...
            >>> Foo.DataFrame({"foo": [1, 2]}).derive()
            shape: (2, 3)
            ┌─────┬────────────┬─────┐
            │ bar ┆ double_bar ┆ foo │
            │ --- ┆ ---        ┆ --- │
            │ i64 ┆ i64        ┆ i64 │
            ╞═════╪════════════╪═════╡
            │ 1   ┆ 2          ┆ 1   │
            │ 2   ┆ 4          ┆ 2   │
            └─────┴────────────┴─────┘

        """
        _require_model(self, "derive")
        return cast(DF, self.lazy().derive(columns=columns).collect())

    def fill_null(
        self: DF,
        value: Any | None = None,
        strategy: Literal[
            "forward", "backward", "min", "max", "mean", "zero", "one", "defaults"
        ]
        | None = None,
        limit: int | None = None,
        matches_supertype: bool = True,
    ) -> DF:
        """Fill null values using a filling strategy, literal, or ``Expr``.

        If ``"defaults"`` is provided as the strategy, the model fields with default
        values are used to fill missing values.

        Args:
            value: Value used to fill null values.
            strategy: Accepts the same arguments as ``polars.DataFrame.fill_null`` in
                addition to ``"defaults"`` which will use the field's default value if
                provided.
            limit: The number of consecutive null values to forward/backward fill.
                Only valid if ``strategy`` is ``"forward"`` or ``"backward"``.
            matches_supertype: Fill all matching supertype of the fill ``value``.


        Returns:
            DataFrame[Model]: A new dataframe with nulls filled in according to the
            provided ``strategy`` parameter.

        Example:
            >>> import patito as pt
            >>> class Product(pt.Model):
            ...     name: str
            ...     price: int = 19
            ...
            >>> df = Product.DataFrame(
            ...     {"name": ["apple", "banana"], "price": [10, None]}
            ... )
            >>> df.fill_null(strategy="defaults")
            shape: (2, 2)
            ┌────────┬───────┐
            │ name   ┆ price │
            │ ---    ┆ ---   │
            │ str    ┆ i64   │
            ╞════════╪═══════╡
            │ apple  ┆ 10    │
            │ banana ┆ 19    │
            └────────┴───────┘

        """
        if strategy != "defaults":  # pragma: no cover
            return cast(  # pyright: ignore[redundant-cast]
                DF,
                super().fill_null(
                    value=value,
                    strategy=strategy,
                    limit=limit,
                    matches_supertype=matches_supertype,
                ),
            )
        _require_model(self, "fill_null")
        return cast(DF, self.lazy().fill_null(strategy="defaults").collect())

    def get(self, predicate: pl.Expr | None = None) -> ModelType:
        """Fetch the single row that matches the given polars predicate.

        If you expect a data frame to already consist of one single row,
        you can use ``.get()`` without any arguments to return that row.

        Raises:
            RowDoesNotExist: If zero rows evaluate to true for the given predicate.
            MultipleRowsReturned: If more than one row evaluates to true for the given
                predicate.
            RuntimeError: The superclass of both ``RowDoesNotExist`` and
                ``MultipleRowsReturned`` if you want to catch both exceptions with the
                same class.

        Args:
            predicate: A polars expression defining the criteria of the filter.

        Returns:
            Model: A pydantic-derived base model representing the given row.

        Example:
            >>> import patito as pt
            >>> import polars as pl
            >>> df = pt.DataFrame({"product_id": [1, 2, 3], "price": [10, 10, 20]})

            The ``.get()`` will by default return a dynamically constructed pydantic
            model if no model has been associated with the given dataframe:

            >>> df.get(pl.col("product_id") == 1)
            UntypedRow(product_id=1, price=10)

            If a Patito model has been associated with the dataframe, by the use of
            :ref:`DataFrame.set_model()<DataFrame.set_model>`, then the given model will
            be used to represent the return type:

            >>> class Product(pt.Model):
            ...     product_id: int = pt.Field(unique=True)
            ...     price: float
            ...
            >>> df.set_model(Product).get(pl.col("product_id") == 1)
            Product(product_id=1, price=10.0)

            You can invoke ``.get()`` without any arguments on dataframes containing
            exactly one row:

            >>> df.filter(pl.col("product_id") == 1).get()
            UntypedRow(product_id=1, price=10)

            If the given predicate matches multiple rows a ``MultipleRowsReturned`` will
            be raised:

            >>> try:
            ...     df.get(pl.col("price") == 10)
            ... except pt.exceptions.MultipleRowsReturned as e:
            ...     print(e)
            ...
            DataFrame.get() yielded 2 rows.

            If the given predicate matches zero rows a ``RowDoesNotExist`` will
            be raised:

            >>> try:
            ...     df.get(pl.col("price") == 0)
            ... except pt.exceptions.RowDoesNotExist as e:
            ...     print(e)
            ...
            DataFrame.get() yielded 0 rows.

        """
        row = self if predicate is None else self.filter(predicate)
        if row.height == 0:
            raise RowDoesNotExist(f"{self.__class__.__name__}.get() yielded 0 rows.")
        if row.height > 1:
            raise MultipleRowsReturned(
                f"{self.__class__.__name__}.get() yielded {row.height} rows."
            )

        if hasattr(self, "model"):
            return self.model.from_row(row)
        else:
            return self._pydantic_model().from_row(row)  # type: ignore

    def iter_models(
        self, validate_df: bool = True, validate_model: bool = False
    ) -> ModelGenerator[ModelType]:
        """Iterate over all rows in the dataframe as pydantic models.

        Args:
            validate_df: If set to ``True``, the dataframe will be validated before
                making models out of each row. If set to ``False``, beware that columns
                need to be the exact same as the model fields.
            validate_model: If set to ``True``, each model will be validated when
                constructing. Disabled by default since df validation should cover this case.

        Yields:
            Model: A pydantic-derived model representing the given row. .to_list() can be
                used to convert the iterator to a list.

        Raises:
            TypeError: If ``DataFrame.set_model()`` has not been invoked prior to
                iteration.

        Example:
            >>> import patito as pt
            >>> import polars as pl
            >>> class Product(pt.Model):
            ...     product_id: int = pt.Field(unique=True)
            ...     price: float

            >>> df = pt.DataFrame({"product_id": [1, 2], "price": [10., 20.]})
            >>> df = df.set_model(Product)
            >>> for product in df.iter_models():
            ...     print(repr(product))
            ...
            Product(product_id=1, price=10.0)
            Product(product_id=2, price=20.0)

        """
        _require_model(self, "iter_models")

        df = self.validate(drop_superfluous_columns=True) if validate_df else self

        def _iter_models_with_validate(
            _df: DataFrame[ModelType],
        ) -> Iterator[ModelType]:
            for row in _df.iter_rows(named=True):
                yield self.model(**row)

        def _iter_models_without_validate(
            _df: DataFrame[ModelType],
        ) -> Iterator[ModelType]:
            for row in _df.iter_rows(named=True):
                yield self.model.model_construct(**row)

        _iter_models = (
            _iter_models_with_validate
            if validate_model
            else _iter_models_without_validate
        )
        return ModelGenerator(_iter_models(df))

    def _pydantic_model(self) -> type[Model]:
        """Dynamically construct patito model compliant with dataframe.

        Returns:
            A pydantic model class where all the rows have been specified as
                `typing.Any` fields.

        """
        from patito.pydantic import Model

        pydantic_annotations = {column: (Any, ...) for column in self.columns}
        return cast(
            type[Model],
            create_model(  # type: ignore
                "UntypedRow",
                __base__=Model,
                **pydantic_annotations,  # pyright: ignore
            ),
        )

    def as_polars(self) -> pl.DataFrame:
        """Convert patito dataframe to polars dataframe."""
        return pl.DataFrame._from_pydf(self._df)

    @classmethod
    def read_csv(  # type: ignore[no-untyped-def]
        cls: type[DF],
        *args,  # noqa: ANN002
        **kwargs,  # noqa: ANN003
    ) -> DF:
        r"""Read CSV and apply correct column name and types from model.

        If any fields have ``derived_from`` specified, the given expression will be used
        to populate the given column(s).

        Args:
            *args: All positional arguments are forwarded to ``polars.read_csv``.
            **kwargs: All keyword arguments are forwarded to ``polars.read_csv``.

        Returns:
            DataFrame[Model]: A dataframe representing the given CSV file data.

        Examples:
            The ``DataFrame.read_csv`` method can be used to automatically set the
            correct column names when reading CSV files without headers.

            >>> import io
            >>> import patito as pt
            >>> class CSVModel(pt.Model):
            ...     a: float
            ...     b: str
            ...
            >>> csv_file = io.StringIO("1,2")
            >>> CSVModel.DataFrame.read_csv(csv_file, has_header=False)
            shape: (1, 2)
            ┌─────┬─────┐
            │ a   ┆ b   │
            │ --- ┆ --- │
            │ f64 ┆ str │
            ╞═════╪═════╡
            │ 1.0 ┆ 2   │
            └─────┴─────┘

            The ``derived_from`` paramater of ``pt.Field`` allows you to specify
            the mapping between the CSV file's column names, and the final column names
            you intend to construct.

            >>> import io
            >>> import patito as pt
            >>> class CSVModel(pt.Model):
            ...     a: float
            ...     b: str = pt.Field(derived_from="source_of_b")
            ...
            >>> csv_file = io.StringIO("a,source_of_b\n1,1")


            # >>> CSVModel.DataFrame.read_csv(csv_file).drop()
            # shape: (1, 2)
            # ┌─────┬─────┐
            # │ a   ┆ b   │
            # │ --- ┆ --- │
            # │ f64 ┆ str │
            # ╞═════╪═════╡
            # │ 1.0 ┆ 1   │
            # └─────┴─────┘

        """
        if not getattr(cls, "model", False):
            return cast(DF, cls._from_pydf(pl.read_csv(*args, **kwargs)._df))

        (
            args,
            kwargs,
            has_header,
            rename_headerless,
            non_derived_cols,
            alias_func,
        ) = _prepare_csv_args(cls.model, args, kwargs, is_scan=False)
        raw_df = pl.read_csv(*args, **kwargs)
        if rename_headerless:
            raw_df = raw_df.rename(dict(zip(raw_df.columns, non_derived_cols)))
        elif has_header and alias_func is not None:
            raw_df = raw_df.rename({col: alias_func(col) for col in raw_df.columns})

        df = cls.model.DataFrame._from_pydf(raw_df._df)
        if cls.model.derived_columns:
            return cast(DF, df.derive())
        present = set(df.columns)
        ordered = [c for c in cls.model.columns if c in present]
        ordered += [c for c in df.columns if c not in ordered]
        return cast(DF, df.select(ordered))

    # --- Type annotation overrides ---
    def filter(  # noqa: D102
        self: DF,
        predicate: pl.Expr | str | pl.Series | list[bool] | np.ndarray[Any, Any] | bool,
    ) -> DF:
        return cast(DF, super().filter(predicate))

    def select(  # noqa: D102
        self: DF,
        *exprs: IntoExpr | Iterable[IntoExpr],
        **named_exprs: IntoExpr,
    ) -> DF:
        return cast(  # pyright: ignore[redundant-cast]
            DF, super().select(*exprs, **named_exprs)
        )

    def with_columns(  # noqa: D102
        self: DF,
        *exprs: IntoExpr | Iterable[IntoExpr],
        **named_exprs: IntoExpr,
    ) -> DF:
        return cast(DF, super().with_columns(*exprs, **named_exprs))
