"""密钥级别。数值即调度优先级，越大越先执行；同级别先到先执行。

users.yaml 中 level 写成员名（如 URGENT）或数值（如 6）均可。
"""
from enum import IntEnum


class KeyLevel(IntEnum):
    DAILY_RESEARCH = 1            # 日常研究
    THESIS = 2                    # 毕业论文
    DOMESTIC_CONFERENCE = 3       # 国内学会
    INTERNATIONAL_CONFERENCE = 4  # 国际学会
    SPECIAL = 5                   # 特殊级别
    URGENT = 6                    # 加急级别

    @property
    def label(self) -> str:
        return _LABELS[self]

    @classmethod
    def parse(cls, value: object) -> "KeyLevel":
        """从成员名（不区分大小写）、中文名或数值解析，无法识别时抛出 ValueError。"""
        if isinstance(value, int) and not isinstance(value, bool):
            return cls(value)
        if isinstance(value, str):
            text = value.strip()
            if text.isdigit():
                return cls(int(text))
            if text.upper() in cls.__members__:
                return cls[text.upper()]
            for level, label in _LABELS.items():
                if text == label:
                    return level
        raise ValueError(f"未知的密钥级别：{value!r}，可选：{', '.join(f'{m.name}({m.value})' for m in cls)}")


_LABELS = {
    KeyLevel.DAILY_RESEARCH: "日常研究",
    KeyLevel.THESIS: "毕业论文",
    KeyLevel.DOMESTIC_CONFERENCE: "国内学会",
    KeyLevel.INTERNATIONAL_CONFERENCE: "国际学会",
    KeyLevel.SPECIAL: "特殊级别",
    KeyLevel.URGENT: "加急级别",
}
