"""轻量显式 StateGraph 状态图编排器。

设计要点：
1. 零外部编排框架依赖：以显式节点、普通边与条件边描述异步状态机。
2. 每个节点接收并返回同一个状态对象（或新的状态对象），按顺序执行至 END。
3. 编译后的图记录逐节点耗时 Trace，并强制最大步数上限，避免路由死循环。
"""

from __future__ import annotations

import time
from typing import Any, Awaitable, Callable, Generic, TypeVar

S = TypeVar("S")

END = "__end__"


class StateGraph(Generic[S]):
    """显式状态图构建器：注册节点、边与条件路由，编译为可执行图。"""

    def __init__(self) -> None:
        self._nodes: dict[str, Callable[[S], Awaitable[S]]] = {}
        self._edges: dict[str, str] = {}
        self._conditional_edges: dict[str, tuple[Callable[[S], str], dict[str, str]]] = {}
        self._entry_point: str | None = None

    def add_node(self, name: str, fn: Callable[[S], Awaitable[S]]) -> StateGraph[S]:
        if name == END:
            raise ValueError(f"Node name {END!r} is reserved for the terminal marker")
        self._nodes[name] = fn
        return self

    def set_entry_point(self, name: str) -> StateGraph[S]:
        self._entry_point = name
        return self

    def add_edge(self, src: str, dst: str) -> StateGraph[S]:
        self._edges[src] = dst
        return self

    def add_conditional_edges(
        self,
        src: str,
        router: Callable[[S], str],
        mapping: dict[str, str],
    ) -> StateGraph[S]:
        self._conditional_edges[src] = (router, dict(mapping))
        return self

    def compile(self) -> CompiledGraph[S]:
        if self._entry_point is None:
            raise ValueError("StateGraph has no entry point; call set_entry_point() first")
        if self._entry_point not in self._nodes:
            raise ValueError(f"Entry point node {self._entry_point!r} is not registered")

        for src, dst in self._edges.items():
            if src not in self._nodes:
                raise ValueError(f"Edge source node {src!r} is not registered")
            if dst != END and dst not in self._nodes:
                raise ValueError(f"Edge destination node {dst!r} is not registered")

        for src, (_, mapping) in self._conditional_edges.items():
            if src not in self._nodes:
                raise ValueError(f"Conditional edge source node {src!r} is not registered")
            for dst in mapping.values():
                if dst != END and dst not in self._nodes:
                    raise ValueError(
                        f"Conditional edge destination node {dst!r} is not registered"
                    )

        return CompiledGraph(
            nodes=dict(self._nodes),
            edges=dict(self._edges),
            conditional_edges=dict(self._conditional_edges),
            entry_point=self._entry_point,
        )


class CompiledGraph(Generic[S]):
    """已编译状态图：按显式边或条件路由异步执行状态转移。"""

    def __init__(
        self,
        *,
        nodes: dict[str, Callable[[S], Awaitable[S]]],
        edges: dict[str, str],
        conditional_edges: dict[str, tuple[Callable[[S], str], dict[str, str]]],
        entry_point: str,
    ) -> None:
        self._nodes = nodes
        self._edges = edges
        self._conditional_edges = conditional_edges
        self._entry_point = entry_point

    async def ainvoke(
        self,
        state: S,
        *,
        max_steps: int = 32,
    ) -> tuple[S, list[dict[str, Any]]]:
        """从入口节点执行至 END，返回 `(final_state, trace)`；超步数抛 RuntimeError。"""
        current = self._entry_point
        trace: list[dict[str, Any]] = []
        steps = 0

        while current != END:
            if current not in self._nodes:
                raise RuntimeError(f"Unknown node {current!r}")
            if steps >= max_steps:
                raise RuntimeError(
                    f"StateGraph exceeded max_steps={max_steps} before reaching {END!r}"
                )

            node_fn = self._nodes[current]
            t0 = time.perf_counter()
            next_state = await node_fn(state)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if next_state is not None:
                state = next_state
            trace.append({"node": current, "duration_ms": round(elapsed_ms, 2)})
            steps += 1

            if current in self._conditional_edges:
                router, mapping = self._conditional_edges[current]
                route_key = router(state)
                if route_key not in mapping:
                    raise RuntimeError(
                        f"Conditional router for node {current!r} returned unknown key "
                        f"{route_key!r}; expected one of {sorted(mapping)}"
                    )
                current = mapping[route_key]
            else:
                current = self._edges.get(current, END)

        return state, trace
