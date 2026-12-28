"""让 python -m splitfate 和安装后的 splitfate 命令使用同一个入口。"""

from .cli.main import main

if __name__ == "__main__":
    raise SystemExit(main())
