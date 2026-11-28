"""ログの設定。

規約（PLAN.md 6.2）:

- 進捗・ログ・警告は**標準エラー出力**へ。標準出力は機械が読む結果だけ。
- ``--log-format json`` で1行1件の JSON（JSON Lines）にできる。
- ``--json`` のときは進捗表示を出さない。
- 色を付けない。進捗バーを出さない。
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any, Final, Literal

from ankyra import PROGRAM_NAME

LogFormat = Literal["text", "json"]

#: ログの出し先。ルートロガーは触らず、本ツールの名前空間だけを設定する。
LOGGER_NAME: Final[str] = PROGRAM_NAME

#: ``logging.LogRecord`` が元から持つ属性。これ以外を「追加情報」として JSON に載せる。
_STANDARD_RECORD_KEYS: Final[frozenset[str]] = frozenset(
    {
        "args",
        "asctime",
        "created",
        "exc_info",
        "exc_text",
        "filename",
        "funcName",
        "levelname",
        "levelno",
        "lineno",
        "module",
        "msecs",
        "message",
        "msg",
        "name",
        "pathname",
        "process",
        "processName",
        "relativeCreated",
        "stack_info",
        "taskName",
        "thread",
        "threadName",
    }
)


class JsonLinesFormatter(logging.Formatter):
    """1行1件の JSON でログを出す。

    ``logger.info("...", extra={"ligand_id": "C1"})`` のように渡した追加情報を
    そのまま JSON のキーにする。機械が後で集計できるようにするため。
    """

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "time": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key not in _STANDARD_RECORD_KEYS and not key.startswith("_"):
                payload[key] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)


class TextFormatter(logging.Formatter):
    """人間が読む形。色は付けない。"""

    def __init__(self) -> None:
        super().__init__(fmt="%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S")


def configure_logging(
    *,
    log_format: LogFormat = "text",
    level: int = logging.INFO,
    quiet: bool = False,
    logfile: str | Path | None = None,
) -> logging.Logger:
    """本ツールのロガーを設定して返す。

    Args:
        log_format: 標準エラー出力の形式。
        level: この水準より下は捨てる。
        quiet: ``--json`` のときに ``True``。標準エラー出力への出力を警告以上に絞る。
        logfile: 指定するとそのファイルにも書く（能動学習の ``activelearning.log``）。
            ファイル側は常に人間が読める形式で書く（PLAN.md 3.3.8 の出力一覧にある）。
    """
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(level)
    # 同じプロセスで2回呼ばれても二重に出力しないようにする
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    # ルートロガーへ伝播させない（他のライブラリの設定に巻き込まれないため）
    logger.propagate = False

    stream_handler = logging.StreamHandler(sys.stderr)
    stream_handler.setLevel(logging.WARNING if quiet else level)
    stream_handler.setFormatter(JsonLinesFormatter() if log_format == "json" else TextFormatter())
    logger.addHandler(stream_handler)

    if logfile is not None:
        path = Path(logfile)
        path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(path, encoding="utf-8")
        file_handler.setLevel(level)
        file_handler.setFormatter(TextFormatter())
        logger.addHandler(file_handler)

    return logger


def get_logger(suffix: str | None = None) -> logging.Logger:
    """本ツールのロガー（または子ロガー）を取る。"""
    if suffix is None:
        return logging.getLogger(LOGGER_NAME)
    return logging.getLogger(f"{LOGGER_NAME}.{suffix}")


__all__ = [
    "LOGGER_NAME",
    "JsonLinesFormatter",
    "LogFormat",
    "TextFormatter",
    "configure_logging",
    "get_logger",
]
