from dataclasses import dataclass


@dataclass(frozen=True)
class Sequence:
    key: str
    values: tuple[float, ...]
    targets: tuple[float, ...]
    valid: tuple[bool, ...]

    def __post_init__(self) -> None:
        if len(self.values) != len(self.targets) or len(self.valid) != len(self.values):
            raise ValueError("values, targets and mask must have equal length")


def sample_data() -> tuple[Sequence, ...]:
    return (
        Sequence("a", (1.0, 2.0, 0.0), (2.0, 4.0, 0.0), (True, True, False)),
        Sequence("b", (3.0,), (6.0,), (True,)),
        Sequence("c", (1.0, 0.0), (2.0, 0.0), (True, False)),
        Sequence("empty", (0.0, 0.0), (0.0, 0.0), (False, False)),
        Sequence("d", (4.0, 5.0), (8.0, 10.0), (True, True)),
    )
