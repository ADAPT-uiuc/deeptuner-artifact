from __future__ import annotations
import math
import random
from typing import Any, Callable, Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from abc import ABC, abstractmethod


class RecordingRNG:
    """random.randint that records every value: the history is the stream the C++ ControlledRNG reads back."""

    def __init__(self):
        self.history: List[int] = []

    def rand_int(self, lo: int, hi: int) -> int:
        """Inclusive on both ends, like C++ rand_int(min, max)."""
        val = random.randint(lo, hi)
        self.history.append(val & 0xFFFFFFFF)
        return val

    def rand_bool(self) -> bool:
        return self.rand_int(0, 1) == 0


@dataclass
class StageSizeInfo:
    """Approximate (w, h, c) of a pipeline stage: the C++ Stage struct's fields used for precondition checks."""
    w: int
    h: int
    c: int

    MAX_SIZE: int = 100_000_000
    MIN_SIZE: int = 100
    MAX_STRIDE: int = 3

    def size(self) -> int:
        return self.w * self.h * self.c

    def may_increase_size(self) -> bool:
        return self.size() < self.MAX_SIZE and self.w <= 8000 and self.h <= 8000 and self.c <= 512

    def may_reduce_size(self) -> bool:
        return self.size() > self.MIN_SIZE

    def random_size_increase_factor(self, rng: RecordingRNG) -> int:
        sz = self.size()
        max_factor = (self.MAX_SIZE + sz - 1) // sz
        if max_factor <= 1:
            return 1
        log_max = math.ceil(math.log2(max_factor))
        lo = max(1, log_max - 3)
        exp = rng.rand_int(lo, log_max)
        return 1 << exp

    def random_size_reduce_factor(self, rng: RecordingRNG) -> int:
        sz = self.size()
        max_factor = (sz + self.MIN_SIZE - 1) // self.MIN_SIZE
        if max_factor <= 1:
            return 1
        hi = math.ceil(math.log2(max_factor))
        exp = rng.rand_int(1, hi)
        return min(8, 1 << exp)

    def random_out_channels(self, rng: RecordingRNG) -> int:
        mn = (self.MIN_SIZE + self.w * self.h - 1) // (self.w * self.h)
        mx = min(512, self.MAX_SIZE // (self.w * self.h))
        if mn >= mx:
            return mn
        return rng.rand_int(mn, mx)


class GrammarNode(ABC):
    """Base of the nodes in a hierarchical choice grammar: sample, mutate, distance, serialize, deserialize."""

    @property
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def sample(self) -> Any: ...

    @abstractmethod
    def mutate(self, value: Any, temperature: float = 0.2) -> Any: ...

    @abstractmethod
    def distance(self, val_a: Any, val_b: Any) -> Tuple[float, float]:
        """Returns (total_weight, weighted_diff), to accumulate across nodes; normalized distance = diff / total."""
        ...

    @abstractmethod
    def serialize(self, value: Any) -> List[int]: ...

    @abstractmethod
    def deserialize(self, ints: List[int], offset: int = 0) -> Tuple[Any, int]:
        """Returns (value, new_offset), the offset after the ints consumed."""
        ...

    def normalized_distance(self, val_a: Any, val_b: Any) -> float:
        total, diff = self.distance(val_a, val_b)
        return diff / total if total > 0 else 0.0


class TerminalNode(GrammarNode):
    """Leaf: one integer choice in [range_min, range_max]; serializes to one integer."""

    def __init__(self, name: str, range_min: int, range_max: int):
        self._name = name
        self.range_min = range_min
        self.range_max = range_max

    @property
    def name(self) -> str:
        return self._name

    @property
    def cardinality(self) -> int:
        return self.range_max - self.range_min + 1

    def sample(self) -> int:
        return random.randint(self.range_min, self.range_max)

    def mutate(self, value: int, temperature: float = 0.2) -> int:
        if random.random() < temperature:
            return self.sample()
        # A step of at most 1, with wrap.
        span = self.range_max - self.range_min
        if span == 0:
            return value
        delta = random.choice([-1, 0, 1])
        return self.range_min + (value - self.range_min + delta) % (span + 1)

    def distance(self, val_a: int, val_b: int) -> Tuple[float, float]:
        span = self.range_max - self.range_min
        if span == 0:
            return 1.0, 0.0
        diff = abs(val_a - val_b) / span
        return 1.0, min(diff, 1.0)

    def serialize(self, value: int) -> List[int]:
        # Cast to uint32 to match C++ rng() return type
        return [value & 0xFFFFFFFF]

    def deserialize(self, ints: List[int], offset: int = 0) -> Tuple[int, int]:
        return ints[offset], offset + 1


class StructNode(GrammarNode):
    """A fixed set of named fields, all always present; serializes as its fields in order."""

    def __init__(self, name: str, fields: List[GrammarNode]):
        self._name = name
        self.fields = fields  # ordered

    @property
    def name(self) -> str:
        return self._name

    def sample(self) -> Dict[str, Any]:
        return {f.name: f.sample() for f in self.fields}

    def mutate(self, value: Dict[str, Any], temperature: float = 0.2) -> Dict[str, Any]:
        result = {}
        for f in self.fields:
            if random.random() < temperature:
                result[f.name] = f.sample()
            else:
                result[f.name] = f.mutate(value[f.name], temperature)
        return result

    def distance(self, val_a: Dict[str, Any], val_b: Dict[str, Any]) -> Tuple[float, float]:
        total, diff = 0.0, 0.0
        for f in self.fields:
            t, d = f.distance(val_a[f.name], val_b[f.name])
            total += t
            diff += d
        return total, diff

    def serialize(self, value: Dict[str, Any]) -> List[int]:
        result = []
        for f in self.fields:
            result.extend(f.serialize(value[f.name]))
        return result

    def deserialize(self, ints: List[int], offset: int = 0) -> Tuple[Dict[str, Any], int]:
        result = {}
        for f in self.fields:
            result[f.name], offset = f.deserialize(ints, offset)
        return result, offset


class SelectNode(GrammarNode):
    """One of N named alternatives; serializes as [choice_index, ...params], the index mirroring rng() % N in C++."""

    def __init__(self, name: str, alternatives: List[Tuple[str, GrammarNode]]):
        """`alternatives`: ordered (name, node) pairs, in the order of the C++ switch."""
        self._name = name
        self.alternatives = alternatives          # [(name, node), ...]
        self._alt_by_name = {n: node for n, node in alternatives}
        self._alt_names = [n for n, _ in alternatives]

    @property
    def name(self) -> str:
        return self._name

    @property
    def num_alternatives(self) -> int:
        return len(self.alternatives)

    def sample(self) -> Dict[str, Any]:
        idx = random.randrange(self.num_alternatives)
        chosen_name, chosen_node = self.alternatives[idx]
        return {
            'choice': chosen_name,
            'choice_idx': idx,
            'params': chosen_node.sample()
        }

    def mutate(self, value: Dict[str, Any], temperature: float = 0.2) -> Dict[str, Any]:
        if random.random() < temperature:
            return self.sample()
        chosen_name = value['choice']
        chosen_node = self._alt_by_name[chosen_name]
        return {
            'choice': chosen_name,
            'choice_idx': value['choice_idx'],
            'params': chosen_node.mutate(value['params'], temperature)
        }

    def distance(self, val_a: Dict[str, Any], val_b: Dict[str, Any]) -> Tuple[float, float]:
        if val_a['choice'] != val_b['choice']:
            return 1.0, 1.0
        chosen_node = self._alt_by_name[val_a['choice']]
        return chosen_node.distance(val_a['params'], val_b['params'])

    def serialize(self, value: Dict[str, Any]) -> List[int]:
        chosen_name = value['choice']
        chosen_node = self._alt_by_name[chosen_name]
        return [value['choice_idx']] + chosen_node.serialize(value['params'])

    def deserialize(self, ints: List[int], offset: int = 0) -> Tuple[Dict[str, Any], int]:
        idx = ints[offset] % self.num_alternatives
        offset += 1
        chosen_name, chosen_node = self.alternatives[idx]
        params, offset = chosen_node.deserialize(ints, offset)
        return {
            'choice': chosen_name,
            'choice_idx': idx,
            'params': params
        }, offset


class SequenceNode(GrammarNode):
    """Variable-length sequence from one template node; serializes as [length, ...element_0, ...element_1, ...]."""

    def __init__(self, name: str, element_template: GrammarNode,
                 min_len: int, max_len: int):
        self._name = name
        self.element_template = element_template
        self.min_len = min_len
        self.max_len = max_len

    @property
    def name(self) -> str:
        return self._name

    def sample(self) -> List[Any]:
        length = random.randint(self.min_len, self.max_len)
        return [self.element_template.sample() for _ in range(length)]

    def mutate(self, value: List[Any], temperature: float = 0.2) -> List[Any]:
        result = [self.element_template.mutate(v, temperature) for v in value]
        if random.random() < temperature and len(result) < self.max_len:
            result.insert(random.randrange(len(result) + 1),
                          self.element_template.sample())
        elif random.random() < temperature and len(result) > self.min_len:
            result.pop(random.randrange(len(result)))
        return result

    def distance(self, val_a: List[Any], val_b: List[Any]) -> Tuple[float, float]:
        len_range = self.max_len - self.min_len
        len_diff = abs(len(val_a) - len(val_b)) / len_range if len_range > 0 else 0.0
        total, diff = 1.0, len_diff
        for a, b in zip(val_a, val_b):
            t, d = self.element_template.distance(a, b)
            total += t
            diff += d
        return total, diff

    def serialize(self, value: List[Any]) -> List[int]:
        result = [len(value)]
        for elem in value:
            result.extend(self.element_template.serialize(elem))
        return result

    def deserialize(self, ints: List[int], offset: int = 0) -> Tuple[List[Any], int]:
        length = ints[offset]
        offset += 1
        result = []
        for _ in range(length):
            elem, offset = self.element_template.deserialize(ints, offset)
            result.append(elem)
        return result, offset


class LazyNode:
    """A grammar node built on first use by a zero-argument `factory`, then cached."""

    def __init__(self, name: str, factory: Callable):
        self._name = name
        self._factory = factory
        self._node = None   # built on first access

    @property
    def name(self) -> str:
        return self._name

    def _get(self):
        if self._node is None:
            self._node = self._factory()
        return self._node

    def sample(self) -> Any:
        return self._get().sample()

    def mutate(self, value: Any, temperature: float = 0.2) -> Any:
        return self._get().mutate(value, temperature)

    def distance(self, val_a: Any, val_b: Any) -> Tuple[float, float]:
        return self._get().distance(val_a, val_b)

    def serialize(self, value: Any) -> List[int]:
        return self._get().serialize(value)

    def deserialize(self, ints: List[int], offset: int = 0) -> Tuple[Any, int]:
        return self._get().deserialize(ints, offset)

    def normalized_distance(self, val_a: Any, val_b: Any) -> float:
        total, diff = self.distance(val_a, val_b)
        return diff / total if total > 0 else 0.0


@dataclass
class StageConfig:
    """One DAG stage: `input_indices` (one, or two for binary_op; sampled outside the grammar) and its `operation`."""
    input_indices: List[int]
    operation: Dict[str, Any]
    size_info: StageSizeInfo

    def __init__(self, input_indices: List[int], operation: Dict[str, Any], size_info: StageSizeInfo):
        self.input_indices = input_indices
        self.operation = operation 
        self.size_info = size_info

    @staticmethod
    def _compute_output_size(
        stage_type: int,
        params,
        f: StageSizeInfo,
        g: StageSizeInfo,
    ) -> StageSizeInfo:
        """Approximate output (w, h, c) per stage type; only the size precondition checks read it."""
        if stage_type in (0, 1, 2):
            return StageSizeInfo(f.w, f.h, f.c)

        elif stage_type == 3:
            return StageSizeInfo(f.w, f.h, f.c)

        elif stage_type == 4:
            return StageSizeInfo(max(1, f.w // 2), max(1, f.h // 2), f.c)

        elif stage_type == 5:
            # activation (relu): same size
            return StageSizeInfo(f.w, f.h, f.c)

        elif stage_type == 6:
            # padding: same size
            return StageSizeInfo(f.w, f.h, f.c)

        elif stage_type == 7:
            # upsample: one dimension grows
            dim = 0
            if isinstance(params, dict):
                dim = params.get("dim", 0)
            factor = 2  # approximate
            if dim == 0:
                return StageSizeInfo(f.w * factor, f.h, f.c)
            else:
                return StageSizeInfo(f.w, f.h * factor, f.c)

        elif stage_type == 8:
            # downsample: one dimension shrinks
            dim = 0
            if isinstance(params, dict):
                dim = params.get("dim", 0)
            factor = 2  # approximate
            if dim == 0:
                return StageSizeInfo(max(1, f.w // factor), f.h, f.c)
            else:
                return StageSizeInfo(f.w, max(1, f.h // factor), f.c)

        elif stage_type in (9, 10, 11):
            return StageSizeInfo(f.w, f.h, f.c)

        elif stage_type == 13:
            # slice: preserves w,h of the index stage
            return StageSizeInfo(f.w, f.h, min(f.c, g.c))

        elif stage_type == 14:
            # aggregation: same size
            return StageSizeInfo(f.w, f.h, f.c)

        else:
            # fallthrough
            return StageSizeInfo(f.w, f.h, f.c)


    def serialize(self, stage_grammar, stage_position: int) -> List[int]:
        """Flat ints in the order of the C++ rng() calls: [i2, i1, ...operation]; i2 is emitted for unary stages too."""

        m = stage_position  # number of preceding stages
        result = []

        # C++ only calls rand_int for i2/i1 when m > 0
        if m > 0:
            if len(self.input_indices) == 2:
                i1, i2 = self.input_indices
            else:
                i1 = self.input_indices[0]
                i2 = self.input_indices[0]
            result.extend([i2, i1])

        result.extend(stage_grammar.serialize(self.operation))
        return result

    @staticmethod
    def deserialize(
        ints: List[int],
        offset: int,
        stage_grammar,
        stage_position: int,
    ) -> Tuple["StageConfig", int]:
        """A StageConfig from the ints at `offset`, i1 and i2 clamped by `stage_position`; returns (stage, offset)."""
        m = stage_position
        i2 = ints[offset] % max(1, m);     offset += 1
        i1 = ints[offset] % max(1, m);     offset += 1

        operation, offset = stage_grammar.deserialize(ints, offset)

        needs_binary = (
            operation.get("choice") in {"binary_op", "fallthrough_binary"}
            and i1 != i2
            and m >= 2
        )
        indices = [i1, i2] if needs_binary else [i1]
        stage_size_info =  StageConfig._compute_output_size(operation.get("choice"), operation.get("params"), stages[i1].size_info, stages[i2].size_info)
        return StageConfig(input_indices=indices, operation=operation, size_info = stage_size_info), offset

    def describe(self, stage_grammar, indent: int = 0) -> str:
        """Human-readable one-liner for logging."""
        pad = "  " * indent
        choice = self.operation.get("choice", "?")
        return f"{pad}inputs={self.input_indices}  op={choice}"


@dataclass
class PipelineConfig:
    """A complete pipeline: a boundary condition (named in describe()) and an ordered list of StageConfigs."""
    boundary: int
    stages: List[StageConfig]

    @staticmethod
    def sample(stage_grammar, max_stages: int = 20) -> "PipelineConfig":
        """Sample in the order of the C++ generate() loop: boundary, then i2, i1 and a stage, max_stages - 2 times."""
        boundary = random.randint(0, 4)
        num_stages = max_stages - 2
        stages = []
        sizes: List[StageSizeInfo] = [StageSizeInfo(2000, 2000, 3)]

        for i in range(num_stages):
            m = i

            if m == 0:
                i2, i1 = 0, 0
            else:
                i2 = random.randint(0, m - 1)
                i1 = random.randint(i2 + 1, m) if i2 + 1 <= m else i2

            valid = False
            operation = None
            while(not valid):
                operation = stage_grammar.sample()
                valid = PipelineConfig.check_validity(operation.get("choice"), i1, i2, sizes[i1], sizes[i2])

            needs_binary = (
                operation.get("choice") in {"binary_op", "fallthrough_binary"}
            )
            indices = [i1, i2] if needs_binary else [i1]
            stage_size_info =  StageConfig._compute_output_size(operation.get("choice"), operation.get("params"), sizes[i1], sizes[i2])
            stages.append(StageConfig(input_indices=indices, operation=operation, size_info = stage_size_info))
            sizes.append(stage_size_info)

        return PipelineConfig(boundary=boundary, stages=stages)

    @staticmethod
    def check_validity(stage_choice: str, i1: int, i2: int, f: StageSizeInfo, g: StageSizeInfo):
        rejected = False

        if stage_choice == "pool2D":
            if not (f.may_reduce_size() and f.w >= 32 and f.h >= 32):
                rejected = True
        elif stage_choice == "upsample":
            if not f.may_increase_size():
                rejected = True
        elif stage_choice == "downsample":
            if not f.may_reduce_size():
                rejected = True
        elif stage_choice == "binary_op" or stage_choice == "fallthrough_binary":
            if i1 == i2:
                rejected = True

        if not rejected:
            return True
        else:
            return False


    def serialize(self, stage_grammar) -> List[int]:
        """Length-prefixed chunks for ControlledRNG: [1, boundary], then [N, i2, i1, stage type, params...] a stage."""
        chunks: List[List[int]] = [[self.boundary]]
        for i, stage in enumerate(self.stages):
            chunks.append(stage.serialize(stage_grammar, stage_position=i))

        result: List[int] = []
        for chunk in chunks:
            result.append(len(chunk))
            result.extend(chunk)
        return result

    @staticmethod
    def deserialize(ints: List[int], stage_grammar, num_stages: int) -> "PipelineConfig":
        offset = 0
        boundary = ints[offset]; offset += 1
        stages = []
        for i in range(num_stages):
            stage, offset = StageConfig.deserialize(
                ints, offset, stage_grammar, stage_position=i
            )
            stages.append(stage)
        return PipelineConfig(boundary=boundary, stages=stages)

    def mutate(self, stage_grammar, temperature: float = 0.2) -> "PipelineConfig":
        """A neighbouring PipelineConfig: boundary, operations, wiring and length change at rate `temperature`."""
        new_boundary = (
            random.randint(0, 4)
            if random.random() < temperature
            else self.boundary
        )

        new_stages: List[StageConfig] = []
        for i, stage in enumerate(self.stages):
            new_op = stage_grammar.mutate(stage.operation, temperature)

            new_indices = list(stage.input_indices)
            if random.random() < temperature:
                new_indices = _sample_indices(i, new_op.get("choice"))

            new_stages.append(StageConfig(
                input_indices=new_indices,
                operation=new_op,
            ))

        if random.random() < temperature and len(new_stages) < 20:
            insert_pos = random.randrange(len(new_stages) + 1)
            op = stage_grammar.sample()
            new_stages.insert(insert_pos, StageConfig(
                input_indices=_sample_indices(insert_pos, op.get("choice")),
                operation=op,
            ))
            _fixup_indices(new_stages)

        elif random.random() < temperature and len(new_stages) > 2:
            remove_pos = random.randrange(len(new_stages))
            new_stages.pop(remove_pos)
            _fixup_indices(new_stages)

        return PipelineConfig(boundary=new_boundary, stages=new_stages)

    def distance(self, other: "PipelineConfig", stage_grammar) -> float:
        """Normalized distance in [0, 1]."""
        total = 1.0
        diff  = abs(self.boundary - other.boundary) / 4.0

        total += 1.0
        diff  += abs(len(self.stages) - len(other.stages)) / 20.0

        for s_a, s_b in zip(self.stages, other.stages):
            total += 1.0
            max_idx = max(len(self.stages), 1)
            idx_diff = sum(
                abs(a - b)
                for a, b in zip(s_a.input_indices, s_b.input_indices)
            )
            diff += min(idx_diff / max_idx, 1.0)

            t, d = stage_grammar.distance(s_a.operation, s_b.operation)
            total += t
            diff  += d

        return diff / total

    def describe(self, stage_grammar) -> str:
        """A multi-line description for log files."""
        boundary_names = [
            "constant_exterior", "repeat_edge", "repeat_image",
            "mirror_image", "mirror_interior",
        ]
        lines = [
            "=== PipelineConfig ===",
            f"boundary : {boundary_names[self.boundary]}",
            f"stages   : {len(self.stages)}",
        ]
        for i, stage in enumerate(self.stages):
            lines.append(stage.describe(stage_grammar, indent=1)
                         .replace("  ", f"  [{i}] ", 1))
        return "\n".join(lines)


def _sample_indices(stage_position: int, choice: str) -> List[int]:
    """Sample valid DAG input indices for a stage at stage_position."""
    m = stage_position
    if m == 0:
        return [0]
    i2 = random.randint(0, m - 1)
    i1 = random.randint(i2 + 1, m) if i2 + 1 <= m else i2
    needs_binary = choice in {"binary_op", "fallthrough_binary"}
    return [i1, i2] if needs_binary and i1 != i2 else [i1]


def _fixup_indices(stages: List[StageConfig]) -> None:
    """Clamp all input_indices into [0, stage_position - 1] after an insert or a removal; in place."""
    for i, stage in enumerate(stages):
        max_idx = max(0, i - 1)
        stage.input_indices = [min(idx, max_idx) for idx in stage.input_indices]
        if not stage.input_indices:
            stage.input_indices = [0]


EXPR_TYPE_COUNT   = 7    # UInt8 UInt16 UInt32 Int8 Int16 Int32 Float32
BIN_OP_COUNT      = 7    # + - * min max / %
BOOL_BIN_OP_COUNT = 2    # && ||
COMP_BIN_OP_COUNT = 6    # == != < <= > >=
EXPR_OP_COUNT     = BIN_OP_COUNT + BOOL_BIN_OP_COUNT + 4 + 5  # = 18
MAX_EXPR_DEPTH    = 3    # practical cap; C++ recurses to ~4 in worst case
NUM_STAGE_TYPES   = 17   # rand_int(0,16) in random_stage()
NUM_BOUNDARY      = 5    # rand_int(0,4) in generate()


def make_leaf_node(num_inputs: int) -> TerminalNode:
    """rand_int(0, num_inputs-1) in make_leaf()."""
    return TerminalNode("leaf_input_idx", 0, num_inputs - 1)


def make_random_type_node() -> TerminalNode:
    """rng() % 7 in random_type()."""
    return TerminalNode("expr_type", 0, EXPR_TYPE_COUNT - 1)


def make_comp_op_node() -> TerminalNode:
    """rng() % 6 in random_condition()."""
    return TerminalNode("comp_op", 0, COMP_BIN_OP_COUNT - 1)


def make_random_condition_node(depth: int, num_inputs: int) -> "StructNode":
    """random_condition(inputs, depth): two random_expr_inner(depth) children, then rng() % 6 for the comparison."""
    return StructNode("condition", [
        make_expr_node(depth, num_inputs),
        make_expr_node(depth, num_inputs),
        make_comp_op_node(),
    ])


def make_expr_node(depth: int, num_inputs: int) -> LazyNode:
    """A LazyNode that builds the expression SelectNode on first access, breaking construction-time recursion."""
    if depth <= 0:
        # A leaf is a terminal: no laziness needed.
        return make_leaf_node(num_inputs)

    def build():
        d   = depth        # capture
        n   = num_inputs   # capture

        alternatives = [
            ("cast", StructNode("cast", [
                make_random_type_node(),
                make_expr_node(d - 1, n),
            ])),

            # case 1: select
            ("select", StructNode("select", [
                make_random_condition_node(max(0, d - 2), n),
                make_expr_node(max(0, d - 1), n),
                make_expr_node(max(0, d - 2), n),
            ])),

            # case 2: bool_not
            ("bool_not", StructNode("bool_not", [
                make_expr_node(max(0, d - 1), n),
            ])),

            # case 3: condition
            ("condition", StructNode("condition_expr", [
                make_random_condition_node(max(0, d - 1), n),
            ])),

            # case 4: pow
            ("pow", StructNode("pow", [
                make_expr_node(max(0, d - 1), n),
                TerminalNode("exp_val", 2, 3),
            ])),

            # case 5: sqrt
            ("sqrt", StructNode("sqrt", [
                make_expr_node(max(0, d - 1), n),
            ])),

            # case 6: abs
            ("abs", StructNode("abs", [
                make_expr_node(max(0, d - 1), n),
            ])),

            # case 7: absd
            ("absd", StructNode("absd", [
                make_expr_node(max(0, d - 1), n),
                make_expr_node(max(0, d - 2), n),
            ])),

            # case 8: lerp
            ("lerp", StructNode("lerp", [
                make_expr_node(max(0, d - 1), n),
                make_expr_node(max(0, d - 2), n),
                TerminalNode("lerp_weight_idx", 0, 2),
            ])),

            # default: bin_op
            ("bin_op", StructNode("bin_op", [
                make_expr_node(max(0, d - 1), n),
                make_expr_node(max(0, d - 2), n),
                TerminalNode("bin_op_idx", 0, BIN_OP_COUNT - 1),
            ])),
        ]

        return SelectNode(f"expr_d{d}", alternatives)

    return LazyNode(f"expr_d{depth}", build)

def make_rand_value_node() -> TerminalNode:
    """rand_value(t): one rand_int whatever the type (bool 0..1, int 1..127, float 0..100); the widest range is used."""
    return TerminalNode("rand_value", 0, 127)


def make_upcast_node() -> TerminalNode:
    return TerminalNode("upcast_flag", 0, 1)


def make_downcast_node() -> SelectNode:
    """set_downcast_type: a rand_int(0,1) flag, then rand_int(1,2) if set and is_int; both are always emitted."""
    return StructNode("downcast", [
        TerminalNode("downcast_flag", 0, 1),
        TerminalNode("downcast_factor", 1, 2),   # consumed only if flag=1 and is_int
    ])


def make_convolve_node(num_inputs: int = 2) -> StructNode:
    """convolve body: the expr depth, then the expr tree; num_inputs (the stencil taps) is a fixed estimate."""
    expr_depth = TerminalNode("convolve_expr_depth", 0, MAX_EXPR_DEPTH)
    return StructNode("convolve_body", [
        expr_depth,
        make_expr_node(MAX_EXPR_DEPTH, num_inputs),
    ])


def make_convolve_r_node() -> StructNode:
    """convolve_r: one rng call, rand_value(type) for the weight coefficient; no set_upcast_types."""
    return StructNode("convolve_r_body", [
        make_rand_value_node(),
    ])


def make_convolve_w_node() -> StructNode:
    """convolve_w: one rng call, rand_value(type) for the weight coefficient; no set_upcast_types."""
    return StructNode("convolve_w_body", [
        make_rand_value_node(),
    ])


def make_convolve2D_unrolled_node() -> StructNode:
    """convolve2D_unrolled: the expr depth, then the expr tree; num_inputs = c * kernel_w * kernel_h, estimated."""
    return StructNode("conv2d_unrolled_body", [
        TerminalNode("conv2d_unrolled_depth", 0, MAX_EXPR_DEPTH),
        make_expr_node(MAX_EXPR_DEPTH, 16),   # 16 = conservative input count
    ])


def make_convolve2D_r_node() -> StructNode:
    """convolve2D_r: set_upcast_types."""
    return StructNode("conv2d_r_body", [
        make_upcast_node(),
    ])


def make_convolve2D_w_node() -> StructNode:
    """convolve2D_w: set_upcast_types."""
    return StructNode("conv2d_w_body", [
        make_upcast_node(),
    ])


def make_pool2D_unrolled_node() -> StructNode:
    """pool2D_unrolled: random_size_reduce_factor -> rand_int(1, log2(max_factor))."""
    return StructNode("pool2d_unrolled_body", [
        TerminalNode("pool_stride_exp", 1, 3),   # 2^1..2^3 = 2..8
    ])


def make_pool2D_r_node() -> StructNode:
    """pool2D_r: random_size_reduce_factor."""
    return StructNode("pool2d_r_body", [
        TerminalNode("pool_r_stride_exp", 1, 3),
    ])


def make_pool2D_w_node() -> StructNode:
    """pool2D_w: random_size_reduce_factor."""
    return StructNode("pool2d_w_body", [
        TerminalNode("pool_w_stride_exp", 1, 3),
    ])


def make_activation_node() -> StructNode:
    """activation -> relu_layer -> set_downcast_type: rand_int(0,1), then a conditional rand_int(1,2)."""
    return StructNode("activation_body", [
        make_downcast_node(),
    ])


def make_upsample_node() -> StructNode:
    """upsample: random_size_increase_factor exponent (~1..4), rand_bool for nearest or linear, an upcast flag."""
    return StructNode("upsample_body", [
        TerminalNode("upsample_factor_exp", 1, 4),
        TerminalNode("upsample_method", 0, 1),      # rand_bool
        make_upcast_node(),                          # for linear path
    ])


def make_downsample_node() -> StructNode:
    """downsample: random_size_reduce_factor exponent, then rand_bool for nearest-neighbour or averaging."""
    return StructNode("downsample_body", [
        TerminalNode("downsample_factor_exp", 1, 3),
        TerminalNode("downsample_method", 0, 1),    # rand_bool
    ])


def make_binary_op_node() -> StructNode:
    """binary_op: rand_int(1,3) for the expr depth, then the expr tree over two inputs, f and g."""
    return StructNode("binary_op_body", [
        TerminalNode("binary_op_depth", 1, 3),
        make_expr_node(3, 2),   # exactly 2 inputs: f.func(...), g.func(...)
    ])


def make_aggregation_node() -> StructNode:
    """aggregation_stage: reduce_dim (0..2), expr_depth (0..1), window_size (1..10), a 1-input expr, agg_type (0..4)."""
    return StructNode("aggregation_body", [
        TerminalNode("reduce_dim",   0, 2),
        TerminalNode("expr_depth",   0, 1),
        TerminalNode("window_size",  1, 10),
        make_expr_node(1, 1),    # depth=1, 1 input (f.func(agg_coords))
        TerminalNode("agg_type",     0, 4),
    ])


def make_tiled_histogram_node() -> StructNode:
    """tiled_histogram: rand_int(1,3) for log2(box_size), box sizes 2..8; no further rng calls."""
    return StructNode("tiled_histogram_body", [
        TerminalNode("box_size_log2", 1, 3),
    ])


def make_all_to_all_node() -> StructNode:
    """all_to_all: no rng calls (dim is fixed=2, redirects to _r if f.c>16)."""
    return StructNode("all_to_all_body", [])


def make_slice_node() -> StructNode:
    """slice: no direct rng calls."""
    return StructNode("slice_body", [])


def make_padding_node() -> StructNode:
    """padding: no rng calls."""
    return StructNode("padding_body", [])


def make_convolve2D_node() -> SelectNode:
    """convolve2D(f, kernel_min, kernel_max): rand_int(0,2) picks the variant."""
    return SelectNode("conv2d_variant", [
        ("unrolled", make_convolve2D_unrolled_node()),
        ("w",        make_convolve2D_w_node()),
        ("r",        make_convolve2D_r_node()),
    ])


def make_pool2D_node() -> SelectNode:
    """pool2D(f, kernel_min, kernel_max): rand_int(0,2) picks the variant."""
    return SelectNode("pool2d_variant", [
        ("unrolled", make_pool2D_unrolled_node()),
        ("w",        make_pool2D_w_node()),
        ("r",        make_pool2D_r_node()),
    ])


def make_stage_grammar() -> SelectNode:
    """SelectNode over all stage types; the choice index is the C++ rand_int(0,16) stage_type."""

    dim_1d  = TerminalNode("dim",    0, 1)
    km_nrw  = TerminalNode("kernel_min", -3,  0)
    kx_nrw  = TerminalNode("kernel_max",  0,  3)
    km_wid  = TerminalNode("kernel_min", -10, 0)
    kx_wid  = TerminalNode("kernel_max",  0, 10)
    km_mid  = TerminalNode("kernel_min",  -5, 0)
    kx_mid  = TerminalNode("kernel_max",   0, 5)

    return SelectNode("stage_type", [
        # 0
        ("convolve",    StructNode("convolve", [
            dim_1d, km_nrw, kx_nrw, make_convolve_node()
        ])),
        # 1
        ("convolve_r",  StructNode("convolve_r", [
            dim_1d, km_wid, kx_wid, make_convolve_r_node()
        ])),
        # 2
        ("convolve_w",  StructNode("convolve_w", [
            dim_1d, km_wid, kx_wid, make_convolve_w_node()
        ])),
        # 3
        ("convolve2D",  StructNode("convolve2D", [
            km_mid, kx_mid, make_convolve2D_node()
        ])),
        # 4
        ("pool2D",      StructNode("pool2D", [
            km_mid, kx_mid, make_pool2D_node()
        ])),
        # 5
        ("activation",  make_activation_node()),
        # 6
        ("padding",     make_padding_node()),
        # 7
        ("upsample",    StructNode("upsample", [
            dim_1d, make_upsample_node()
        ])),
        # 8
        ("downsample",  StructNode("downsample", [
            dim_1d, make_downsample_node()
        ])),
        # 9
        ("all_to_all",   make_all_to_all_node()),
        # 10
        ("all_to_all_r", make_all_to_all_node()),
        # 11
        ("all_to_all_w", make_all_to_all_node()),
        ("fallthrough_binary", make_binary_op_node()),
        # 13
        ("slice",        make_slice_node()),
        # 14
        ("aggregation",  make_aggregation_node()),
        # 15
        ("fallthrough_binary", make_binary_op_node()),
        ("binary_op",    make_binary_op_node()),
    ])


def make_halide_pipeline_grammar() -> StructNode:
    """The full pipeline grammar: 'boundary' in [0, 4] and 'stages'; DAG wiring (i1, i2) is PipelineConfig's."""
    return StructNode("pipeline", [
        TerminalNode("boundary", 0, NUM_BOUNDARY - 1),
        SequenceNode(
            "stages",
            element_template=make_stage_grammar(),
            min_len=2,
            max_len=20,
        ),
    ])
