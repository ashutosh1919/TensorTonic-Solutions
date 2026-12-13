
def grad_add(inputs: list, output: float) -> list:
    """
    z = a + b
    dz/da = 1
    dz/db = 1
    """
    return [1, 1]


def grad_mul(inputs: list, output: float) -> list:
    """
    z = a*b
    dz/da = b
    dz/db = a
    """
    a, b = inputs
    return [b, a]


def grad_tanh(inputs: list, output: float) -> list:
    """
    z = tanh(a)
    dz/da = 1 - z^2
    """
    return [1 - output ** 2]


def local_vjp(operation: str, inputs: list, output: float, upstream_gradient: float) -> list:
    """
    Returns a list of float gradient contributions in input order.
    """
    local_gradient = None
    if operation == "add":
        local_gradient = grad_add(inputs, output)
    elif operation == "mul":
        local_gradient = grad_mul(inputs, output)
    elif operation == "tanh":
        local_gradient = grad_tanh(inputs, output)
    else:
        raise RuntimeError(f"Invalid operation: {operation}")

    return [x * upstream_gradient for x in local_gradient]
