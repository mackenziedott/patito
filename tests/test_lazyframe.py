"""Tests for LazyFrame parity, validation modes, and lazy I/O helpers."""

from __future__ import annotations

import asyncio
import enum
import io
from datetime import date, datetime
from pathlib import Path
from typing import Literal, Optional

import polars as pl
import pytest
from polars.testing import assert_frame_equal
from pydantic import AliasGenerator, ConfigDict

import patito as pt
from patito.exceptions import (
    DataFrameValidationError,
    MultipleRowsReturned,
    RowDoesNotExist,
)
from patito.validators import validate
from tests.examples import SmallModel


def test_lazyframe_init_and_from_existing() -> None:
    """LazyFrame() and from_existing() should wrap polars LazyFrames zero-copy."""

    class Item(pt.Model):
        a: int

    pl_lf = pl.LazyFrame({"a": [1, 2]})

    wrapped = pt.LazyFrame(pl_lf)
    assert isinstance(wrapped, pt.LazyFrame)
    assert wrapped.collect().to_dicts() == [{"a": 1}, {"a": 2}]

    model_wrapped = Item.LazyFrame(pl_lf)
    assert isinstance(model_wrapped, Item.LazyFrame)
    assert model_wrapped.model is Item
    assert isinstance(model_wrapped.collect(), Item.DataFrame)

    with pytest.raises(ValueError, match="Cannot specify 'schema'"):
        Item.LazyFrame(pl_lf, schema={"a": pl.Int64})
    with pytest.raises(ValueError, match="Cannot specify 'schema'"):
        Item.LazyFrame(pl_lf, schema_overrides={"a": pl.Int64})
    with pytest.raises(ValueError, match="Cannot specify 'schema'"):
        Item.LazyFrame(pl_lf, orient="row")

    from_ex = Item.LazyFrame.from_existing(pl_lf)
    assert isinstance(from_ex, Item.LazyFrame)
    assert from_ex.model is Item

    untyped_from_ex = pt.LazyFrame.from_existing(pl_lf)
    assert isinstance(untyped_from_ex, pt.LazyFrame)
    assert not hasattr(untyped_from_ex, "model")

    with pytest.raises(TypeError, match="expects a polars.LazyFrame"):
        Item.LazyFrame.from_existing(pl.DataFrame({"a": [1]}))  # type: ignore[arg-type]


def test_lazyframe_as_polars_and_set_model() -> None:
    """as_polars() should unwrap to plain pl.LazyFrame and set_model() attaches model."""

    class Product(pt.Model):
        id: int

    lf = pt.LazyFrame({"id": [1, 2]}).set_model(Product)
    assert lf.model is Product

    plain = lf.as_polars()
    assert type(plain) is pl.LazyFrame
    assert not isinstance(plain, pt.LazyFrame)
    assert plain.collect().to_dicts() == [{"id": 1}, {"id": 2}]


def test_lazyframe_model_preservation_across_chained_ops() -> None:
    """Model subclass should be preserved across chained LazyFrame operations."""

    class Item(pt.Model):
        a: int
        b: str

    lf = Item.LazyFrame({"a": [3, 1, 2, 2], "b": ["c", "a", "b", "b"]})
    transformed = (
        lf.with_columns((pl.col("a") * 2).alias("c"))
        .filter(pl.col("a") >= 1)
        .select(["a", "b", "c"])
        .rename({"c": "d"})
        .sort("a")
        .unique(subset=["a", "b"], maintain_order=True)
        .slice(0, 3)
        .head(3)
        .tail(3)
        .limit(3)
        .clone()
        .cache()
    )
    assert isinstance(transformed, Item.LazyFrame)
    assert transformed.model is Item
    assert isinstance(transformed.collect(), Item.DataFrame)


def test_lazyframe_collect_background_and_async() -> None:
    """collect(background=True) and collect_async() should return Patito DataFrames."""

    class Item(pt.Model):
        a: int

    lf = Item.LazyFrame({"a": [1, 2, 3]})

    # background=True -> wrapped InProcessQuery
    ipq = lf.collect(background=True)
    df_bg = ipq.fetch_blocking()  # type: ignore[attr-defined]
    assert isinstance(df_bg, Item.DataFrame)
    assert df_bg.model is Item
    assert df_bg.to_dicts() == [{"a": 1}, {"a": 2}, {"a": 3}]

    # Polling fetch() until ready (may return None or a wrapped DataFrame)
    ipq2 = lf.collect(background=True)
    fetched = None
    while fetched is None:
        fetched = ipq2.fetch()  # type: ignore[attr-defined]
    assert isinstance(fetched, Item.DataFrame)
    assert fetched.to_dicts() == [{"a": 1}, {"a": 2}, {"a": 3}]

    # Unmodeled LazyFrame collect(background=True)
    unmodeled_ipq = pt.LazyFrame({"a": [1]}).collect(background=True)
    unmodeled_df = unmodeled_ipq.fetch_blocking()  # type: ignore[attr-defined]
    assert type(unmodeled_df) is pt.DataFrame

    # collect_async()
    async def _run() -> pt.DataFrame[Item]:
        return await lf.collect_async()

    async_df = asyncio.run(_run())
    assert isinstance(async_df, Item.DataFrame)
    assert async_df.model is Item
    assert async_df.to_dicts() == [{"a": 1}, {"a": 2}, {"a": 3}]


def test_lazyframe_validation_rules() -> None:
    """LazyFrame validation should enforce all schema, null, dtype, enum, bound, unique, and constraint checks."""

    class Color(enum.Enum):
        RED = "red"
        BLUE = "blue"

    class Inner(pt.Model):
        x: int = pt.Field(gt=0)
        y: Optional[str] = None

    class FullModel(pt.Model):
        id: int = pt.Field(unique=True)
        score: float = pt.Field(ge=0.0, le=100.0, multiple_of=0.5)
        code: str = pt.Field(pattern=r"^A\d+$", min_length=2, max_length=4)
        color: Color
        tag: Literal["x", "y"]
        tags: list[Literal["a", "b"]]
        nums: list[int]
        opt_nums: Optional[list[Optional[int]]] = None
        inner: Inner
        opt_inner: Optional[Inner] = None
        inners: list[Optional[Inner]]
        fraction: float = pt.Field(constraints=pt.field.sum() == 1.0)
        even: int = pt.Field(constraints=[pl.col("even") % 2 == 0])

    valid_lf = pl.LazyFrame(
        {
            "id": [1, 2],
            "score": [10.5, 99.0],
            "code": ["A1", "A123"],
            "color": ["red", "blue"],
            "tag": ["x", "y"],
            "tags": [["a", "b"], []],
            "nums": [[1, 2], []],
            "opt_nums": [[1, None], None],
            "inner": [{"x": 1, "y": "ok"}, {"x": 2, "y": None}],
            "opt_inner": [{"x": 3, "y": "z"}, None],
            "inners": [[{"x": 1, "y": "a"}, None], [{"x": 2, "y": None}]],
            "fraction": [0.25, 0.75],
            "even": [2, 4],
        }
    )

    validated = FullModel.validate(valid_lf)
    assert isinstance(validated, FullModel.LazyFrame)
    assert validated.model is FullModel

    # Streaming engine check
    validated_stream = FullModel.validate(valid_lf, engine="streaming")
    assert isinstance(validated_stream, FullModel.LazyFrame)

    # Enum dtype
    enum_lf = valid_lf.with_columns(
        pl.col("color").cast(pl.Enum(["red", "blue"])),
        pl.col("tag").cast(pl.Enum(["x", "y"])),
    )
    FullModel.validate(enum_lf)

    # Invalid rows across multiple rules
    invalid_lf = valid_lf.with_columns(
        pl.Series("id", [1, 1]),
        pl.Series("score", [-1.0, 100.25]),
        pl.Series("code", ["B1", "A12345"]),
        pl.Series("color", ["green", "blue"]),
        pl.Series("tag", ["z", "y"]),
        pl.Series("tags", [["a", "bad"], []]),
        pl.Series("nums", [[1, None], []]),
        pl.Series("inner", [{"x": -5, "y": "ok"}, {"x": 2, "y": None}]),
        pl.Series("inners", [[{"x": -1, "y": "a"}, None], [{"x": 2, "y": None}]]),
        pl.Series("fraction", [0.1, 0.2]),
        pl.Series("even", [1, 4]),
    )
    with pytest.raises(DataFrameValidationError) as exc_info:
        FullModel.validate(invalid_lf)
    locs = {e["loc"] for e in exc_info.value.errors()}
    assert {
        ("nums",),
        ("id",),
        ("score",),
        ("code",),
        ("color",),
        ("tag",),
        ("tags",),
        ("inner.x",),
        ("inners.x",),
        ("fraction",),
        ("even",),
    }.issubset(locs)


def test_lazyframe_validation_empty_frames_and_all_null_structs() -> None:
    """Empty LazyFrames and all-null optional structs should validate cleanly."""

    class Inner(pt.Model):
        x: int = pt.Field(gt=0)

    class ModelWithChecks(pt.Model):
        id: int = pt.Field(unique=True)
        val: int = pt.Field(ge=0)
        frac: float = pt.Field(constraints=pt.field.sum() == 1.0)
        lbl: Literal["a", "b"]
        items: list[int]
        opt_inner: Optional[Inner] = None
        opt_list_inner: Optional[list[Optional[Inner]]] = None

    empty_lf = pl.LazyFrame(
        schema={
            "id": pl.Int64,
            "val": pl.Int64,
            "frac": pl.Float64,
            "lbl": pl.String,
            "items": pl.List(pl.Int64),
            "opt_inner": pl.Struct({"x": pl.Int64}),
            "opt_list_inner": pl.List(pl.Struct({"x": pl.Int64})),
        }
    )
    ModelWithChecks.validate(empty_lf)

    all_null_structs = pl.LazyFrame(
        {
            "id": [1, 2],
            "val": [0, 1],
            "frac": [0.5, 0.5],
            "lbl": ["a", "b"],
            "items": [[], []],
            "opt_inner": [None, None],
            "opt_list_inner": [None, [None]],
        },
        schema={
            "id": pl.Int64,
            "val": pl.Int64,
            "frac": pl.Float64,
            "lbl": pl.String,
            "items": pl.List(pl.Int64),
            "opt_inner": pl.Struct({"x": pl.Int64}),
            "opt_list_inner": pl.List(pl.Struct({"x": pl.Int64})),
        },
    )
    ModelWithChecks.validate(all_null_structs)


def test_wrong_dtype_struct_and_bounded_column_no_crash() -> None:
    """Wrong dtype for Struct/List[Struct] or bounded columns must report ColumnDTypeError without panicking."""

    class Inner(pt.Model):
        x: int

    class Outer(pt.Model):
        s: Inner
        ls: list[Inner]
        n: int = pt.Field(gt=0)
        c: int = pt.Field(constraints=pt.field > 0)

    bad_lf = pl.LazyFrame(
        {"s": [1, 2], "ls": ["a", "b"], "n": ["x", "y"], "c": ["p", "q"]}
    )
    with pytest.raises(DataFrameValidationError) as exc_info:
        Outer.validate(bad_lf)
    errors = exc_info.value.errors()
    assert len(errors) == 4
    assert all(e["type"] == "type_error.columndtype" for e in errors)
    assert {e["loc"] for e in errors} == {("s",), ("ls",), ("n",), ("c",)}

    # Also verify eager DataFrame does not panic
    with pytest.raises(DataFrameValidationError) as eager_exc:
        Outer.validate(bad_lf.collect())
    assert {e["type"] for e in eager_exc.value.errors()} == {"type_error.columndtype"}


def test_validate_modes_schema_only_and_deferred(tmp_path: Path) -> None:
    """Verify full, schema_only, and deferred validation modes end-to-end."""

    class Metric(pt.Model):
        value: int = pt.Field(gt=0)
        label: str

    # Sentinel map_batches raises if rows are ever scanned
    def _fail_if_executed(df: pl.DataFrame) -> pl.DataFrame:
        raise AssertionError("Row scan should not execute in schema_only mode!")

    unscanned_bad_values = pl.LazyFrame({"value": [-5], "label": ["bad"]}).map_batches(
        _fail_if_executed,
        schema={"value": pl.Int64, "label": pl.String},
        predicate_pushdown=False,
        projection_pushdown=False,
        slice_pushdown=False,
        streamable=False,
    )

    # schema_only passes without executing scan even though value < 0
    res = Metric.validate(unscanned_bad_values, mode="schema_only")
    assert isinstance(res, Metric.LazyFrame)

    # schema_only still catches missing/superfluous/dtype errors immediately
    bad_schema_lf = pl.LazyFrame({"value": ["oops"], "extra": [1]})
    with pytest.raises(DataFrameValidationError) as schema_exc:
        Metric.validate(bad_schema_lf, mode="schema_only")
    assert {e["type"] for e in schema_exc.value.errors()} == {
        "type_error.missingcolumns",
        "type_error.superfluouscolumns",
        "type_error.columndtype",
    }

    # schema_only also works on eager DataFrame
    Metric.validate(pl.DataFrame({"value": [-1], "label": ["ok"]}), mode="schema_only")

    # deferred catches schema errors immediately
    with pytest.raises(DataFrameValidationError):
        Metric.validate(bad_schema_lf, mode="deferred")

    # deferred does NOT raise until collect() or sink_parquet()
    bad_values_lf = pl.LazyFrame({"value": [-1, 2], "label": ["a", "b"]})
    deferred_bad = Metric.validate(bad_values_lf, mode="deferred")
    assert isinstance(deferred_bad, Metric.LazyFrame)

    with pytest.raises(DataFrameValidationError):
        deferred_bad.collect()

    with pytest.raises(DataFrameValidationError):
        deferred_bad.collect(engine="streaming")

    bad_out = tmp_path / "bad.parquet"
    with pytest.raises(DataFrameValidationError):
        deferred_bad.sink_parquet(bad_out)
    assert not bad_out.exists()

    # deferred passes valid data through collect() and sink_parquet()
    good_lf = pl.LazyFrame({"value": [1, 2], "label": ["a", "b"]})
    deferred_good = Metric.validate(good_lf, mode="deferred")
    assert deferred_good.collect().to_dicts() == [
        {"value": 1, "label": "a"},
        {"value": 2, "label": "b"},
    ]
    good_out = tmp_path / "good.parquet"
    deferred_good.sink_parquet(good_out)
    assert pl.read_parquet(good_out).to_dicts() == [
        {"value": 1, "label": "a"},
        {"value": 2, "label": "b"},
    ]

    # deferred is rejected for eager DataFrame
    with pytest.raises(ValueError, match="only supported for LazyFrame"):
        Metric.validate(pl.DataFrame({"value": [1], "label": ["a"]}), mode="deferred")  # type: ignore[arg-type]

    # Invalid mode raises ValueError
    with pytest.raises(ValueError, match="Invalid validation mode"):
        validate(good_lf, Metric, mode="bogus")  # type: ignore[arg-type]


def test_validate_drop_superfluous_and_alias_generator_lazy_and_eager() -> None:
    """drop_superfluous_columns works after alias_generator on both LazyFrame and DataFrame."""

    class Aliased(pt.Model):
        model_config = ConfigDict(
            alias_generator=AliasGenerator(validation_alias=str.title)
        )
        My_Val_A: int

    orig_lf = pl.LazyFrame({"my_val_a": [1], "extra": [99]})
    validated_lf = Aliased.validate(orig_lf, drop_superfluous_columns=True)
    assert validated_lf.collect_schema().names() == ["My_Val_A"]
    assert validated_lf.collect().to_dicts() == [{"My_Val_A": 1}]
    # Original LazyFrame must not be mutated
    assert orig_lf.collect_schema().names() == ["my_val_a", "extra"]

    # DataFrame.validate() must return the dropped frame (regression fix)
    df = Aliased.DataFrame({"my_val_a": [1], "extra": [99]})
    validated_df = df.validate(drop_superfluous_columns=True)
    assert validated_df.columns == ["My_Val_A"]
    assert validated_df.to_dicts() == [{"My_Val_A": 1}]

    # LazyFrame.validate() requires model
    with pytest.raises(TypeError, match="set_model"):
        pt.LazyFrame({"a": [1]}).validate()


def test_lazyframe_drop_and_fill_null_defaults() -> None:
    """LazyFrame.drop() and fill_null(strategy='defaults') should match DataFrame behavior."""

    class Nested(pt.Model):
        foo: int = 2
        small: Optional[SmallModel] = None

    class DefaultModel(pt.Model):
        foo: int = 2
        bar: Optional[str] = "default"
        nested: Optional[Nested] = None

    lf = DefaultModel.LazyFrame({"foo": [1, None], "extra": [9, 10]})
    dropped = lf.drop()
    assert isinstance(dropped, DefaultModel.LazyFrame)
    assert dropped.collect_schema().names() == ["foo"]

    # No-op drop when no extra columns exist
    assert dropped.drop().collect_schema().names() == ["foo"]

    # Explicit column drop, multi-arg drop, and strict=False
    assert lf.drop("extra").collect_schema().names() == ["foo"]
    assert lf.drop("foo", "extra").collect_schema().names() == []
    assert lf.drop("missing", strict=False).collect_schema().names() == ["foo", "extra"]

    # fill_null(strategy="defaults") on non-empty and empty frames
    filled = dropped.fill_null(strategy="defaults")
    assert isinstance(filled, DefaultModel.LazyFrame)
    assert filled.collect().to_dicts() == [
        {"foo": 1, "bar": "default", "nested": None},
        {"foo": 2, "bar": "default", "nested": None},
    ]

    empty_filled = DefaultModel.LazyFrame(schema={"foo": pl.Int64}).fill_null(
        strategy="defaults"
    )
    assert empty_filled.collect_schema() == pl.Schema(DefaultModel.dtypes)
    assert empty_filled.collect().height == 0

    # Non-defaults strategy delegates to polars
    fwd = DefaultModel.LazyFrame({"foo": [1, None]}).fill_null(strategy="forward")
    assert fwd.collect()["foo"].to_list() == [1, 1]

    # Model with no defaults returns self
    class NoDefaults(pt.Model):
        x: int

    nd = NoDefaults.LazyFrame({"x": [1]})
    assert nd.fill_null(strategy="defaults") is nd

    # Unmodeled guards
    unmodeled = pt.LazyFrame({"a": [1]})
    with pytest.raises(TypeError, match="set_model"):
        unmodeled.drop()
    with pytest.raises(TypeError, match="set_model"):
        unmodeled.fill_null(strategy="defaults")


def test_lazyframe_get_and_iter_models_and_lazy_examples() -> None:
    """LazyFrame.get(), iter_models(), Model.iter_models(lf), and lazy_examples()."""

    class Product(pt.Model):
        product_id: int = pt.Field(unique=True)
        price: float

    lf = Product.lazy_examples({"product_id": [1, 2], "price": [10.0, 20.0]})
    assert isinstance(lf, Product.LazyFrame)
    assert lf.model is Product

    one = lf.get(pl.col("product_id") == 1)
    assert isinstance(one, Product)
    assert one.product_id == 1 and one.price == 10.0

    untyped = pt.LazyFrame({"product_id": [1], "price": [10.0]}).get()
    assert untyped.product_id == 1

    with pytest.raises(RowDoesNotExist, match="yielded 0 rows"):
        lf.get(pl.col("product_id") == 999)

    with pytest.raises(MultipleRowsReturned, match="more than 1 row"):
        lf.get(pl.col("price") > 0)

    # iter_models on LazyFrame and via Model.iter_models
    with_extra = lf.with_columns(pl.lit("x").alias("extra"))
    items = with_extra.iter_models().to_list()
    assert items == [
        Product(product_id=1, price=10.0),
        Product(product_id=2, price=20.0),
    ]
    items_cls = Product.iter_models(with_extra.as_polars()).to_list()
    assert items_cls == items

    with pytest.raises(TypeError, match="set_model"):
        pt.LazyFrame({"a": [1]}).iter_models()


def test_lazyframe_cast_unalias_derive_guards_and_behavior() -> None:
    """cast(), unalias(), and derive() should enforce model guards and cache schema."""
    unmodeled = pt.LazyFrame({"a": [1]})
    with pytest.raises(TypeError, match="set_model"):
        unmodeled.cast()
    with pytest.raises(TypeError, match="set_model"):
        unmodeled.unalias()
    with pytest.raises(TypeError, match="set_model"):
        unmodeled.derive()

    class Typed(pt.Model):
        d: date
        dt: datetime
        n: int = pt.Field(dtype=pl.UInt16)

    lf = Typed.LazyFrame({"d": [0], "dt": [0], "n": ["7"]}).cast()
    assert lf.collect_schema() == pl.Schema(
        {"d": pl.Date, "dt": pl.Datetime(), "n": pl.UInt16}
    )
    assert lf.collect().to_dicts()[0]["n"] == 7

    class Empty(pt.Model):
        pass

    empty_lf = Empty.LazyFrame()
    assert empty_lf.cast() is empty_lf


def test_lazyframe_scan_io_helpers(tmp_path: Path) -> None:
    """scan_csv, scan_parquet, scan_ndjson, and scan_ipc should apply model schema and derive."""

    class DerivedCSV(pt.Model):
        a: str
        b: int
        double_b: int = pt.Field(derived_from=2 * pl.col("b"))

    csv_path = tmp_path / "data.csv"
    csv_path.write_text("b,a\n3,hello\n")

    lf_csv = DerivedCSV.LazyFrame.scan_csv(csv_path)
    assert isinstance(lf_csv, DerivedCSV.LazyFrame)
    assert lf_csv.collect_schema() == pl.Schema(
        {"a": pl.String, "b": pl.Int64, "double_b": pl.Int64}
    )
    assert lf_csv.collect().to_dicts() == [{"a": "hello", "b": 3, "double_b": 6}]

    # Headerless CSV
    no_hdr_path = tmp_path / "nohdr.csv"
    no_hdr_path.write_text("hello,3\n")
    lf_nohdr = DerivedCSV.LazyFrame.scan_csv(no_hdr_path, has_header=False)
    assert lf_nohdr.collect().to_dicts() == [{"a": "hello", "b": 3, "double_b": 6}]

    # AliasGenerator (instance & callable) and non-seekable stream
    class Aliased(pt.Model):
        model_config = ConfigDict(alias_generator=str.upper)
        A: str
        B: int

    aliased_csv = tmp_path / "aliased.csv"
    aliased_csv.write_text("a,b\n1,2\n")
    lf_aliased = Aliased.LazyFrame.scan_csv(aliased_csv)
    assert lf_aliased.collect().to_dicts() == [{"A": "1", "B": 2}]

    class NonSeekableBytes(io.RawIOBase):
        def __init__(self, data: bytes) -> None:
            self._buf = io.BytesIO(data)

        def readable(self) -> bool:
            return True

        def readinto(self, b: bytearray) -> int:  # type: ignore[override]
            chunk = self._buf.read(len(b))
            b[: len(chunk)] = chunk
            return len(chunk)

    lf_stream = Aliased.LazyFrame.scan_csv(NonSeekableBytes(b"a,b\n5,6\n"))
    assert lf_stream.collect().to_dicts() == [{"A": "5", "B": 6}]

    # Unmodeled scan_csv returns plain pt.LazyFrame
    assert type(pt.LazyFrame.scan_csv(aliased_csv)) is pt.LazyFrame

    # Parquet / NDJSON / IPC
    base_df = pl.DataFrame({"a": ["hello"], "b": [3]})
    pq_path = tmp_path / "data.parquet"
    ndjson_path = tmp_path / "data.ndjson"
    ipc_path = tmp_path / "data.ipc"
    base_df.write_parquet(pq_path)
    base_df.write_ndjson(ndjson_path)
    base_df.write_ipc(ipc_path)

    for scanned in (
        DerivedCSV.LazyFrame.scan_parquet(pq_path),
        DerivedCSV.LazyFrame.scan_ndjson(ndjson_path),
        DerivedCSV.LazyFrame.scan_ipc(ipc_path),
    ):
        assert isinstance(scanned, DerivedCSV.LazyFrame)
        assert_frame_equal(
            scanned.collect().as_polars(),
            pl.DataFrame({"a": ["hello"], "b": [3], "double_b": [6]}),
        )

    assert type(pt.LazyFrame.scan_parquet(pq_path)) is pt.LazyFrame
    assert type(pt.LazyFrame.scan_ndjson(ndjson_path)) is pt.LazyFrame
    assert type(pt.LazyFrame.scan_ipc(ipc_path)) is pt.LazyFrame


def test_optional_and_nested_list_enum_validation() -> None:
    """Enum/Literal validation must not silently bypass Optional/list/nested-list wrappers."""

    class Color(enum.Enum):
        RED = "red"
        BLUE = "blue"

    class EnumCombos(pt.Model):
        opt_list_lit: Optional[list[Literal["a", "b"]]] = None
        list_opt_lit: list[Optional[Literal["a", "b"]]]
        opt_list_opt_lit: Optional[list[Optional[Literal["a", "b"]]]] = None
        opt_list_enum: Optional[list[Color]] = None
        list_opt_enum: list[Optional[Color]]
        nested_list_lit: list[list[Literal["x", "y"]]]
        req_list_lit: list[Literal["a", "b"]]

    valid_lf = pl.LazyFrame(
        {
            "opt_list_lit": [["a"], [], None],
            "list_opt_lit": [["a", None], [], ["b"]],
            "opt_list_opt_lit": [["a", None], [], None],
            "opt_list_enum": [["red"], [], None],
            "list_opt_enum": [["blue", None], [], ["red"]],
            "nested_list_lit": [[["x", "y"], []], [], [["x"]]],
            "req_list_lit": [["a"], ["b"], []],
        }
    )
    EnumCombos.validate(valid_lf)

    invalid_lf = pl.LazyFrame(
        {
            "opt_list_lit": [["INVALID"], None],
            "list_opt_lit": [["INVALID", None], ["a"]],
            "opt_list_opt_lit": [["INVALID", None], None],
            "opt_list_enum": [["green"], None],
            "list_opt_enum": [["green", None], ["red"]],
            "nested_list_lit": [[["x", "BAD"]], []],
            "req_list_lit": [["a"], ["a", None]],
        }
    )
    with pytest.raises(DataFrameValidationError) as exc_info:
        EnumCombos.validate(invalid_lf)
    locs = {e["loc"] for e in exc_info.value.errors()}
    assert locs == {
        ("opt_list_lit",),
        ("list_opt_lit",),
        ("opt_list_opt_lit",),
        ("opt_list_enum",),
        ("list_opt_enum",),
        ("nested_list_lit",),
        ("req_list_lit",),
    }

    # Null outer list on non-nullable list[Literal] should only emit MissingValuesError,
    # not a phantom RowValueError({None}).
    class ReqListOnly(pt.Model):
        tags: list[Literal["a", "b"]]

    with pytest.raises(DataFrameValidationError) as outer_null_exc:
        ReqListOnly.validate(
            pl.LazyFrame({"tags": [["a"], None]}, schema={"tags": pl.List(pl.String)})
        )
    outer_errors = outer_null_exc.value.errors()
    assert len(outer_errors) == 1
    assert outer_errors[0]["type"] == "value_error.missingvalues"


def test_unique_invalid_dtype_reports_dtype_error_without_crash() -> None:
    """unique=True on an invalid-dtype column (e.g. pl.Object) must not crash."""

    class UniqueObj(pt.Model):
        id: int = pt.Field(unique=True)

    obj_lf = pl.DataFrame(
        {"id": pl.Series("id", [object(), object()], dtype=pl.Object)}
    ).lazy()
    with pytest.raises(DataFrameValidationError) as exc_info:
        UniqueObj.validate(obj_lf)
    errors = exc_info.value.errors()
    assert len(errors) == 1
    assert errors[0]["type"] == "type_error.columndtype"
    assert errors[0]["loc"] == ("id",)


def test_non_optional_struct_and_list_struct_null_no_duplicate_inner_error() -> None:
    """Null outer Struct or null List[Struct] element should not emit duplicate inner field errors."""

    class Inner(pt.Model):
        x: int

    class Outer(pt.Model):
        inner: Inner
        items: list[Inner]

    bad_lf = pl.LazyFrame(
        {
            "inner": [{"x": 1}, None],
            "items": [[{"x": 1}, None], [{"x": 2}]],
        }
    )
    with pytest.raises(DataFrameValidationError) as exc_info:
        Outer.validate(bad_lf)
    errors = exc_info.value.errors()
    assert {e["loc"] for e in errors} == {("inner",), ("items",)}
    assert all(e["type"] == "value_error.missingvalues" for e in errors)


def test_validator_edge_cases_review_fixes() -> None:
    """Empty constraints, struct constraints, pl.all(), multi-bound dedup, columns=[], bad inputs, AliasGenerator."""

    class Inner(pt.Model):
        x: int

    class EdgeModel(pt.Model):
        a: str = pt.Field(min_length=3, pattern=r"^A\d+$")
        b: int = pt.Field(constraints=[])
        c: int = pt.Field(constraints=pl.all().is_not_null())
        items: list[Inner] = pt.Field(constraints=pt.field.list.len() > 0)

    # Single row violating BOTH min_length and pattern counts as 1 row
    bad_lf = pl.LazyFrame(
        {
            "a": ["x"],
            "b": [1],
            "c": [1],
            "items": [[]],
        },
        schema={
            "a": pl.String,
            "b": pl.Int64,
            "c": pl.Int64,
            "items": pl.List(pl.Struct({"x": pl.Int64})),
        },
    )
    with pytest.raises(DataFrameValidationError) as exc_info:
        EdgeModel.validate(bad_lf)
    errs = {e["loc"]: e["msg"] for e in exc_info.value.errors()}
    assert errs[("a",)] == "1 row with out of bound values."
    assert "does not match custom constraints" in errs[("items",)]

    # columns=[] validates 0 columns (does not fall back to all columns)
    EdgeModel.validate(pl.LazyFrame({"unrelated": [1]}), columns=[])
    with pytest.raises(ValueError, match="Cannot specify both"):
        EdgeModel.validate(
            pl.LazyFrame({"a": ["A12"]}),
            columns=[],
            drop_superfluous_columns=True,
        )

    # Unsupported input raises clear TypeError
    with pytest.raises(TypeError, match="Expected a polars DataFrame"):
        validate(pl.Series("a", [1]), EdgeModel)  # type: ignore[arg-type]

    # AliasGenerator with only serialization_alias should be a no-op (not AssertionError)
    class SerOnlyAlias(pt.Model):
        model_config = ConfigDict(
            alias_generator=AliasGenerator(serialization_alias=str.upper)
        )
        a: int

    SerOnlyAlias.validate(pl.LazyFrame({"a": [1]}))

    # Deferred mode freezes columns list before .collect()
    cols = ["a"]
    deferred = EdgeModel.validate(
        pl.LazyFrame({"a": ["A12"], "b": [1], "c": [1], "items": [[{"x": 1}]]}),
        columns=cols,
        allow_missing_columns=True,
        allow_superfluous_columns=True,
        mode="deferred",
    )
    cols.append("items")
    assert deferred.collect().height == 1


def test_clear_and_filter_false_preserve_model_subclass() -> None:
    """clear() and filter(False) must preserve Patito LazyFrame/DataFrame subclass and .model."""

    class Item(pt.Model):
        a: int

    lf = Item.LazyFrame({"a": [1, 2]})
    cleared = lf.clear()
    assert isinstance(cleared, Item.LazyFrame)
    assert cleared.model is Item
    assert isinstance(cleared.collect(), Item.DataFrame)

    lf_empty = lf.filter(False)
    assert isinstance(lf_empty, Item.LazyFrame)
    assert lf_empty.model is Item
    lf_empty.validate()

    df = Item.DataFrame({"a": [1, 2]})
    df_empty = df.filter(False)
    assert isinstance(df_empty, Item.DataFrame)
    assert df_empty.model is Item
    df_empty.validate()


def test_collect_background_cancel_concurrent_async_and_gevent_mock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Typed background cancel, eager collect_async scheduling, and gevent wrapper."""

    class Item(pt.Model):
        a: int

    lf = Item.LazyFrame({"a": [1, 2, 3]})

    # Overloaded background=True requires no type: ignore
    ipq = lf.collect(background=True)
    assert isinstance(ipq.fetch_blocking(), Item.DataFrame)
    ipq_cancel = lf.collect(background=True)
    ipq_cancel.cancel()

    # Verify collect_async schedules eagerly BEFORE await
    scheduled: list[str] = []

    class _FakeFuture:
        def __await__(self):
            async def _val() -> pl.DataFrame:
                return pl.DataFrame({"a": [1]})

            return _val().__await__()

    def _fake_collect_async(self, *, gevent: bool = False, **kwargs):  # type: ignore[no-untyped-def]
        if gevent:

            class _FakeGevent:
                result = "sentinel_result"

                def get(
                    self, block: bool = True, timeout: float | None = None
                ) -> pl.DataFrame:
                    return pl.DataFrame({"a": [42]})

            return _FakeGevent()
        scheduled.append("started")
        return _FakeFuture()

    monkeypatch.setattr(pl.LazyFrame, "collect_async", _fake_collect_async)
    coro1 = lf.collect_async()
    coro2 = lf.collect_async()
    assert scheduled == ["started", "started"]

    async def _await_both() -> tuple[pt.DataFrame[Item], pt.DataFrame[Item]]:
        return await coro1, await coro2

    r1, r2 = asyncio.run(_await_both())
    assert isinstance(r1, Item.DataFrame) and isinstance(r2, Item.DataFrame)

    gevent_res = lf.collect_async(gevent=True)
    assert gevent_res.result == "sentinel_result"
    got = gevent_res.get()
    assert isinstance(got, Item.DataFrame)
    assert got.to_dicts() == [{"a": 42}]


def test_lazyframe_cast_nested_and_list_struct_and_noop() -> None:
    """cast(strict=False) aligns nested structs and list[Struct], and skips no-op casts."""

    class Leaf(pt.Model):
        k: int
        opt: Optional[str] = None

    class Outer(pt.Model):
        leaf: Leaf
        leaves: list[Leaf]

    lf = Outer.LazyFrame(
        {
            "leaf": [{"k": 1}, None],
            "leaves": [[{"k": 2}], []],
        }
    )
    casted = lf.cast(strict=False)
    assert casted.collect_schema() == pl.Schema(Outer.dtypes)
    assert casted.collect().to_dicts() == [
        {"leaf": {"k": 1, "opt": None}, "leaves": [{"k": 2, "opt": None}]},
        {"leaf": None, "leaves": []},
    ]
    # Second cast with matching schema is a no-op returning self
    assert casted.cast(strict=False) is casted


def test_lazyframe_derive_chains_self_ref_cycle_and_missing() -> None:
    """derive() handles chained str derived_from, self-ref, cycles, and unknown columns."""

    class Chained(pt.Model):
        a: int
        c: int = pt.Field(derived_from="b")
        b: int = pt.Field(derived_from=2 * pl.col("a"))

    res = Chained.LazyFrame({"a": [3]}).derive(columns=["c"]).collect()
    assert res.to_dicts() == [{"a": 3, "c": 6}]

    class SelfRef(pt.Model):
        a: int = pt.Field(derived_from=pl.col("a") * 2)

    assert SelfRef.LazyFrame({"a": [4]}).derive().collect().to_dicts() == [{"a": 8}]

    class Cyclic(pt.Model):
        x: int = pt.Field(derived_from=pl.col("y") + 1)
        y: int = pt.Field(derived_from=pl.col("x") + 1)

    with pytest.raises(ValueError, match="Circular derived_from"):
        Cyclic.LazyFrame({"z": [1]}).derive()

    # Non-existent requested column is ignored safely
    assert Chained.LazyFrame({"a": [3]}).derive(
        columns=["does_not_exist"]
    ).collect().columns == ["a"]


def test_lazyframe_iter_models_single_scan() -> None:
    """LazyFrame.iter_models() should scan the lazy plan only once."""

    class Item(pt.Model):
        a: int

    scan_count = 0

    def _counting_pass(df: pl.DataFrame) -> pl.DataFrame:
        nonlocal scan_count
        scan_count += 1
        return df

    lf = Item.LazyFrame(
        pl.LazyFrame({"a": [1, 2]}).map_batches(
            _counting_pass,
            schema={"a": pl.Int64},
            predicate_pushdown=False,
            projection_pushdown=False,
            slice_pushdown=False,
            streamable=False,
        )
    )
    assert lf.iter_models().to_list() == [Item(a=1), Item(a=2)]
    assert scan_count == 1


def test_lazyframe_unalias_alias_path_and_choices_and_missing_non_aliased() -> None:
    """LazyFrame.unalias() supports AliasPath/AliasChoices and tolerates missing allow_missing fields."""
    from pydantic import AliasChoices, AliasPath

    class Aliased(pt.Model):
        first: str = pt.Field(validation_alias=AliasPath("names", 0))
        second: str = pt.Field(
            validation_alias=AliasChoices("sec", AliasPath("names", 1))
        )
        optional_missing: Optional[str] = pt.Field(default=None, allow_missing=True)

    lf = Aliased.LazyFrame({"names": [["Alice", "Bob"]]})
    res = lf.unalias().collect()
    assert res.to_dicts() == [{"first": "Alice", "second": "Bob"}]


def test_csv_and_ndjson_review_fixes(tmp_path: Path) -> None:
    """Headerless derived CSVs, schema=/dtypes= respect, list[BytesIO], scan_ndjson alias_generator, zero-derived scan_parquet."""

    class DerivedMiddle(pt.Model):
        a: str
        double_b: int = pt.Field(derived_from=2 * pl.col("b"))
        b: int

    # Headerless CSV with middle derived field AND extra trailing column
    mid_csv = tmp_path / "mid.csv"
    mid_csv.write_text("hello,3,extra\n")
    lf_mid = DerivedMiddle.LazyFrame.scan_csv(mid_csv, has_header=False)
    assert lf_mid.collect().to_dicts() == [
        {
            "a": "hello",
            "double_b": 6,
            "b": 3,
            "column_3"
            if int(pl.__version__.split(".")[0]) < 2
            else "column_2": "extra",
        }
    ]
    df_mid = DerivedMiddle.DataFrame.read_csv(mid_csv, has_header=False)
    assert df_mid["b"].to_list() == [3] and df_mid["double_b"].to_list() == [6]

    # Explicit schema= must not be clobbered by default schema_overrides
    class Simple(pt.Model):
        a: int
        b: str

    simple_csv = tmp_path / "simple.csv"
    simple_csv.write_text("a,b\n1,x\n")
    lf_schema = Simple.LazyFrame.scan_csv(
        simple_csv, schema={"a": pl.Int32, "b": pl.String}
    )
    assert lf_schema.collect_schema() == pl.Schema({"a": pl.Int32, "b": pl.String})

    # list[BytesIO] with alias_generator must rewind streams cleanly
    class Aliased(pt.Model):
        model_config = ConfigDict(alias_generator=str.upper)
        A: str
        B: int

    bufs = [io.BytesIO(b"a,b\n1,2\n"), io.BytesIO(b"a,b\n3,4\n")]
    lf_bufs = Aliased.LazyFrame.scan_csv(bufs)
    assert lf_bufs.collect().to_dicts() == [{"A": "1", "B": 2}, {"A": "3", "B": 4}]

    # scan_ndjson applies alias_generator
    ndjson_path = tmp_path / "aliased.ndjson"
    ndjson_path.write_text('{"a": "1", "b": 2}\n')
    lf_ndjson = Aliased.LazyFrame.scan_ndjson(ndjson_path)
    assert lf_ndjson.collect().to_dicts() == [{"A": "1", "B": 2}]

    # Zero-derived scan_parquet does not crash at plan creation even for missing file
    # (confirming no eager collect_schema() / derive() is executed).
    missing_pq = tmp_path / "nonexistent.parquet"
    lf_unscanned = Simple.LazyFrame.scan_parquet(missing_pq)
    assert isinstance(lf_unscanned, Simple.LazyFrame)


def test_dataframe_unmodeled_guards_and_drop_none_error(tmp_path: Path) -> None:
    """DataFrame guards name DataFrame (not LazyFrame), unmodeled read_csv works, and drop(None, col) raises."""
    df = pt.DataFrame({"a": [1, None]})
    for fn in (
        lambda: df.cast(),
        lambda: df.derive(),
        lambda: df.unalias(),
        lambda: df.fill_null(strategy="defaults"),
        lambda: df.validate(),
        lambda: df.drop(),
    ):
        with pytest.raises(TypeError, match="DataFrame.set_model"):
            fn()

    with pytest.raises(TypeError, match="cannot be None"):
        pt.LazyFrame({"a": [1]}).drop(None, "a")
    with pytest.raises(TypeError, match="cannot be None"):
        pt.DataFrame({"a": [1]}).drop(None, "a")

    csv_path = tmp_path / "raw.csv"
    csv_path.write_text("a\n1\n")
    raw_df = pt.DataFrame.read_csv(csv_path)
    assert type(raw_df) is pt.DataFrame
    assert raw_df.to_dicts() == [{"a": 1}]


def test_lazyframe_polars_v2_height_kwarg() -> None:
    """LazyFrame.__init__ forwards Polars 2.x-only kwargs such as height=."""
    if int(pl.__version__.split(".")[0]) < 2:
        pytest.skip("height= kwarg requires Polars 2.x")

    import warnings

    class Item(pt.Model):
        a: int

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lf = Item.LazyFrame(height=3)
    assert isinstance(lf, Item.LazyFrame)
    assert lf.collect().height == 3
