import numpy as np
from typing import Literal, Union
from pydantic import BaseModel


class LeafNode(BaseModel):
    id: str
    value: float
    grad: float | None = None


class OpNode(BaseModel):
    id: str
    op: str
    parents: list[str]
    value: float | None = None
    grad: float | None = None


class GradComputation:

    @classmethod
    def grad(cls, operation: Literal["add", "mul", "tanh"], inputs: list[float], output: float, upstream_grad: float) -> list[float]:
        local_grad = None
        if operation == "add":
            local_grad = cls._grad_add(inputs, output)
        elif operation == "mul":
            local_grad = cls._grad_mul(inputs, output)
        elif operation == "tanh":
            local_grad = cls._grad_tanh(inputs, output)
        else:
            raise RuntimeError(f"Invalida operation {operation}")
        assert isinstance(local_grad, list) and len(local_grad) > 0
        return [upstream_grad * l_grad for l_grad in local_grad]

    @classmethod
    def _grad_add(cls, inputs: list[float], output: float) -> list[float]:
        """
        z = a + b
        dz/da = 1
        dz/db = 1
        """
        return [1, 1]

    @classmethod
    def _grad_mul(cls, inputs: list[float], output: float) -> list[float]:
        """
        z = a*b
        dz/da = b
        dz/db = a
        """
        # not performing assertion considering it is learning code
        return [inputs[1], inputs[0]]

    @classmethod
    def _grad_tanh(cls, inputs: list[float], output: float) -> list[float]:
        """
        z = tanh(a)
        dz/da = 1-z^2
        """
        return [1 - output ** 2]


class ComputationGraph:
    """
    Building a computation dependency graph
    """

    def __init__(self, leaves: list[LeafNode], operations: list[OpNode]):
        self.id_to_node = {
            obj.id: obj for obj in leaves + operations
        }
        self.graph = self.build()

    def get_node(self, node_id: str) -> Union[LeafNode, OpNode]:
        return self.id_to_node[node_id]

    def build(self) -> dict:
        graph = {
            obj_id: [] for obj_id in self.id_to_node
        }
        for node_id in self.id_to_node:
            node = self.id_to_node[node_id]
            if isinstance(node, OpNode):
                graph[node.id] = node.parents
        return graph

    def compute_op(self, operation: Literal["add", "mul", "tanh"], inputs: list[float]) -> float:
        if operation == "add":
            return inputs[0] + inputs[1]
        elif operation == "mul":
            return inputs[0] * inputs[1]
        elif operation == "tanh":
            return np.tanh(inputs[0])
        else:
            raise RuntimeError(f"Invalida operation {operation}")

    def forward(self, node_id: str) -> float:
        node = self.id_to_node[node_id]
        node.grad = None  # Make grad None every forward pass to easily avoid redundant compute in backward
        if isinstance(node, LeafNode):
            return node.value
        parents = node.parents
        inputs = [self.forward(p_id) for p_id in parents]
        output = self.compute_op(node.op, inputs)
        node.value = output
        return node.value
    
    def backward(self, node_id: str, upstream_grad: float = 1) -> None:
        # Make sure that forward is already called
        node = self.id_to_node[node_id]
        if isinstance(node, LeafNode):
            node.grad = upstream_grad  # local grad is 1
            return
        inputs = [self.id_to_node[n_id].value for n_id in node.parents]
        output = node.value
        print(inputs, output, node.op)
        grad = GradComputation.grad(
            node.op,
            inputs,
            output,
            upstream_grad
        )
        node.grad = upstream_grad
        for n_id, n_grad in zip(node.parents, grad):
            self.backward(n_id, n_grad)


def reverse_mode_autodiff(leaves: list, operations: list, output_id: str) -> tuple:
    """
    Returns a tuple of the float output and a leaf-ID-to-float-gradient dictionary.

    leaves = [{"id": ..., "value": ...}]
    operations = [{id": ..., "op": ..., "parents": [{"id": ...}]}]
    """
    leaf_nodes = [
        LeafNode(**l) for l in leaves
    ]
    op_nodes = [
        OpNode(**o) for o in operations
    ]
    graph = ComputationGraph(leaf_nodes, op_nodes)
    graph.forward(output_id)
    graph.backward(output_id)
    output_node = graph.get_node(output_id)
    leaf_grads = {
        l.id: l.grad for l in leaf_nodes if l.grad != None
    }
    return (output_node.value, leaf_grads)
