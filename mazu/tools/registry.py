from mazu.tools.base import Tool


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Tool '{tool.name}' is already registered")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def schemas(self) -> list[dict]:
        return [tool.to_schema() for tool in self._tools.values()]

    def read_only_schemas(self) -> list[dict]:
        return [
            tool.to_schema()
            for tool in self._tools.values()
            if not tool.destructive and tool.name not in ("save_skill", "create_checkpoint")
        ]
