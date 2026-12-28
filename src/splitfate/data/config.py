"""解析配置文件，核对字段、文件位置和单题设置。"""

import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path, PureWindowsPath
from typing import Any

from ..errors import InputError, Location
from ..types import Bench
from .sheets import text_lines


def path_inside(folder: Path, value: str, where: Location, kind: str = "bench") -> Path:
    """只允许相对路径，逐级解析符号链接后再次检查目标是否在配置目录中。"""
    windows = PureWindowsPath(value)
    if not windows.anchor and ".." not in windows.parts and "\0" not in value:
        try:
            target = (folder / value).resolve()
        except (OSError, RuntimeError, ValueError) as exc:
            raise InputError(
                f"{where.zh}：路径无法解析，请检查文件名和符号链接。",
                f"Check the filename and symbolic links for the unresolved path in {where.en}.",
            ) from exc
        if target.is_relative_to(folder):
            return target
    raise InputError(
        f"{where.zh}：路径不安全，请使用配置文件夹内的相对路径，不能包含 .. 或链接到外部。",
        f"Replace the unsafe path in {where.en} with a relative path inside the {kind} folder without .. or external links.",
    )


def config_line(lines: list[str], key: str) -> int | None:
    """TOML 解析后不保留行号。按字段名定位赋值行，不能确定时不标行号。"""
    pattern = re.compile(rf"""^\s*\[?\s*["']?{re.escape(key)}["']?\s*[=.\]]""")
    return next((i for i, line in enumerate(lines, 1) if pattern.match(line)), None)


def check_setting(key: str, value: object, where: Location) -> None:
    """配置文件和 Python 入口共用文字与分组设置的检查，布尔值不能作为整数。"""
    minimum = {"seed": 0, "folds": 2, "repeats": 1}
    if key in minimum:
        if type(value) is not int or value < minimum[key]:
            raise InputError(
                f"{where.zh}：分组设置无效，请填写不小于 {minimum[key]} 的整数。",
                f"Enter an integer of at least {minimum[key]} for the split setting in {where.en}.",
            )
        if key != "seed" and value > 1000:
            raise InputError(
                f"{where.zh}：分组设置过大，请填写不超过 1000 的整数。",
                f"Reduce the split setting in {where.en} to at most 1000.",
            )
    elif not isinstance(value, str) or not value.strip():
        raise InputError(
            f"{where.zh}：内容为空或类型不对，请填写非空字符串。",
            f"Replace the invalid value in {where.en} with a non-empty string.",
        )


def check_bench(bench: Bench) -> None:
    """直接创建的试题可以省略可选字段，表格还可以传路径对象或列映射。"""
    for item in fields(bench):
        key = item.name
        value = getattr(bench, key)
        if key in ("observations", "source", "license", "unit") and value is None:
            continue
        if key in ("observations", "outcomes") and (
            isinstance(value, Path) or hasattr(value, "keys")
        ):
            continue
        check_setting(key, value, Location(f"Bench 的 {key}", f"Bench.{key}"))


@dataclass
class Config:
    """记录配置文件或其中一段的位置，让不同配置的字段检查共用行号和报错。"""

    name: str
    lines: list[str]
    offset: int = 0  # 当前段之前的行数

    def where(self, key: str) -> Location:
        """在当前段内找到字段对应的赋值行。"""
        index = config_line(self.lines, key)
        position = f" 第 {index + self.offset} 行" if index else ""
        location = f" on line {index + self.offset}" if index else ""
        return Location(f"{self.name}{position}，{key}", f"{self.name}{location}, {key}")

    def check_fields(
        self, data: Mapping[str, object], known: set[str], required: tuple[str, ...]
    ) -> None:
        """拒绝未知或缺少的字段，避免拼写错误让某项设置悄悄失效。"""
        for key in data:
            if key in known:
                continue
            where = self.where(key)
            raise InputError(
                f"{where.zh}：未知字段，请检查拼写或删除该字段。",
                f"Correct or remove the unknown field in {where.en}.",
            )
        for key in required:
            if key not in data:
                raise InputError(
                    f"{self.name}，{key}：缺少必填字段，请补上 {key}。",
                    f"Add the missing required field {key} to {self.name}.",
                )


def read_config(path: str | Path, kind: str) -> tuple[Path, Config, dict[str, Any]]:
    """先核对配置文件所在目录，再按 TOML 读取声明，保留原文用于定位字段。"""
    config = Path(path)
    try:
        folder = config.parent.resolve()
    except (OSError, RuntimeError, ValueError) as exc:
        raise InputError(
            f"{config.name}，配置目录无法解析，请检查路径。",
            f"Check the path to {config.name} because its folder cannot be resolved.",
        ) from exc
    file = path_inside(folder, config.name, Location(f"{config.name}，配置文件", config.name), kind)
    text = "".join(text_lines(file))
    lines = text.splitlines()
    try:
        data = tomllib.loads(text)
    except (ValueError, RecursionError) as exc:
        # Python 3.12 的 TOML 错误只在文字中给出行号，超长整数和过深嵌套另抛异常。
        match = re.search(r"at line (\d+)", str(exc))
        if not match and "end of document" not in str(exc):
            raise InputError(
                f"{config.name} TOML 格式有误，请检查赋值和引号。",
                f"Check assignments and quotes to fix the TOML syntax in {config.name}.",
            ) from exc
        line = int(match[1]) if match else len(lines)
        key = lines[line - 1].partition("=")[0].strip() if line <= len(lines) else ""
        raise InputError(
            f"{config.name} 第 {line} 行，{key or '配置'}：TOML 格式有误，请检查赋值和引号。",
            f"Check assignments and quotes to fix the TOML syntax in {config.name} on line {line} near {key or 'the assignment'}.",
        ) from exc

    return folder, Config(config.name, lines), data


def load_bench(path: str | Path) -> Bench:
    """读取声明式 TOML，检查字段和设置，将表格路径固定在配置文件所在目录内。"""
    folder, config, data = read_config(path, "bench")
    config.check_fields(
        data,
        {item.name for item in fields(Bench)},
        ("name", "question", "same_start", "shared", "outcomes"),
    )
    for key, value in data.items():
        where = config.where(key)
        check_setting(key, value, where)
        if key in ("outcomes", "observations"):
            data[key] = path_inside(folder, value, where)
    return Bench(**data)
