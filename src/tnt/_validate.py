"""Argument checks shared by the public API."""


def check_type(value: object, expected: type | tuple[type, ...], name: str) -> None:
    """Reject a value of the wrong type; booleans never pass as numbers.

    Args:
        value: The value to check.
        expected: Accepted type or types.
        name: Argument name used in the message.

    Raises:
        TypeError: If value is not an instance of expected.
    """
    types = expected if isinstance(expected, tuple) else (expected,)
    if not isinstance(value, types) or (isinstance(value, bool) and bool not in types):
        wanted = " or ".join(kind.__name__ for kind in types)
        raise TypeError(f"{name} must be {wanted}, got {type(value).__name__}")


def check_int(value: object, name: str, *, minimum: int | None = None) -> int:
    """Return value as an integer at least minimum.

    Args:
        value: The value to check.
        name: Argument name used in the message.
        minimum: Smallest accepted value, if any.

    Returns:
        The value.

    Raises:
        TypeError: If value is not an integer.
        ValueError: If value is below minimum.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be int, got {type(value).__name__}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {value}")
    return value


def check(condition: bool, message: str) -> None:
    """Raise ValueError with message unless condition holds.

    Args:
        condition: The requirement.
        message: Error message.

    Raises:
        ValueError: If condition is false.
    """
    if not condition:
        raise ValueError(message)
